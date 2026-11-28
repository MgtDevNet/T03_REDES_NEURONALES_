# Ensamble MLP de 30 semillas frente al GLM

Esta carpeta concentra los artefactos que antes estaban en la raíz del proyecto. El ensamble promedia cada cuantil por observación entre los checkpoints de las semillas 42–71; no promedia parámetros ni entrena un modelo adicional.

- `pronosticos_ensamble_mlp_30_semillas.csv`: 65.220 claves comunes ruta-fecha-ventana-horizonte, P05/P10/P50/P75/P90/P95 de MLP y GLM.
- `metricas_globales_ensamble.csv`: métricas globales de media de corridas, ensamble y GLM.
- `metricas_por_ventana_y_horizonte.csv`: resultados agregados por ventana y tramo de horizonte.
- `metricas_por_ruta_ensamble_vs_glm.csv`: MAE/RMSE por ruta.
- `metricas_individuales_30_semillas.csv`: resultados individuales de las 30 semillas.
- `auditoria_archivos_semillas.csv` y `resumen_auditoria_y_diferencias.json`: auditoría de cobertura de archivos y diferencia de pronósticos.

Los archivos se regeneran con `python -m modulo1_demanda.src.mlp.consolidar_ensamble`. Los cálculos usan únicamente la intersección común con GLM. La media por cuantil es una regla de combinación de cuantiles, no una mezcla exacta de distribuciones.
