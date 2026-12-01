# Módulo 1 — Pronóstico de Demanda y Planeación de la Operación

**Datos primarios:** *Operación de pasajeros y despachos por carretera* (Superintendencia de Transporte, `datos.gov.co`, `eh75-8ah6`), catálogo geográfico *DIVIPOLA* (DANE, `gdxc-w37w`) y calendario oficial colombiano (Ley 51 de 1983 y Decreto 1373 de 2007).  
**Conjunto de datos definitivo congelado:** **853 rutas activas** (`238` con par bidireccional exacto `A↔B`), `1,294,001` filas diarias válidas en tres bloques continuos (`B1: 2021–2023`, `B2: ene–nov 2025`, `B3: ene–mar 2026`), sin fuga de información y con separación explícita entre `dia_sin_registro_origen` y `dia_anomalo_cero_pax`.

---

## 1. Comparación Final Integrada (Muestra Pareada Exacta: 58,590 obs., 808 rutas)

Todos los modelos comparten exactamente las mismas fronteras temporales (`Train: B1 + ene–jul 2025`, `Val: ago–sep 2025`, `Test: W1 oct-2025, W2 nov-2025, W3 mar-2026`), las mismas **58,590 observaciones válidas** y el mismo denominador `MASE` de entrenamiento (`lag_7 = 63.9633` pax).

| Modelo | Tipo | # Params | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% (Anchura) | IC 90% (Anchura) | Costo Q3 `P90` (M COP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional | Base | 0 | 69.81 | 166.70 | 1.0914 | — | — | — | — | \$108,719.9 |
| GLM Poisson Global | Referencia | ~900 | 65.57 | 153.17 | 1.0252 | — | — | — | — | — |
| GLM Poisson Específico (por ruta) | Referencia | ~32,400 | 60.38 | 139.42 | 0.9440 | 30.19 | 16.42 | 77.40% (182.2) | 88.14% (257.0) | \$55,915.2 |
| MLP Global Ensamble (30 sem.) | DL Denso | 324,996 | 73.71 | 174.44 | 1.1523 | 36.85 | 19.54 | 82.80% (214.3) | 90.51% (324.8) | — |
| DeepAR Optimizado Ensamble (30 sem.) | DL Autorregresivo | 85,954 | 59.58 | 138.79 | 0.9315 | 29.79 | 14.69 | 78.45% (160.5) | 87.32% (206.4) | \$49,596.2 |
| **GRU Global Ensamble (30 sem.)** | **DL Secuencial** | **134,038** | **51.41** | **121.20** | **0.8037** | **25.70** | **12.82** | **80.60% (158.1)** | **88.87% (216.3)** | **\$44,770.3** |

* **Ganador:** **`GRU Global Encoder–Decoder`** (`gru_h128_l1_d15_lr1e3`, 1 capa, 30 semillas `42..71`): reduce el MAE en **-13.7%** vs. DeepAR Optimizado, **-14.9%** vs. GLM Específico y **-30.3%** vs. MLP; gana en **542/808 rutas (67.1%)** frente a DeepAR, **675/808 (83.5%)** frente a GLM y **725/808 (89.7%)** frente a MLP, y logra el menor costo económico de desajuste (`$44,770.3 M COP`, ahorrando `$4,825.9 M COP` vs. DeepAR y `$11,144.9 M COP` vs. GLM).
* **Planeación de flota y conductores (`W1`, GRU `P90`, `configs/operacion.yaml`):** `4,860.5` buses/día (`12,740.3` conductores/día) bajo cota unidireccional, o **`3,766.1` buses/día (`9,918.0` conductores/día, `-22.5%`)** bajo coordinación por corredor bidireccional (`par_id`).

---

## 2. Estructura de Artefactos

* `configs/`: parámetros operativos (`operacion.yaml`, normativa CST Art. 161 / Ley 2101 de 2021 / Ley 2466 de 2025 Art. 11 + PESV Res. 40595 de 2022) y configuraciones de entrenamiento (`gru.yaml`, `gru_demo.yaml`, `gru_search.yaml`, `deepar_optimizado.yaml`, `mlp.yaml`, `mlp_demo.yaml`).
* `src/`: extracción, calendario, construcción de dataset (`build_dataset.py`), modelos de referencia (`modelos_referencia.py`), `flota.py`, interfaz de inferencia (`predict.py`), análisis Q1–Q4 (`preguntas_negocio.py`), visor HTML (`build_app_html.py`) y subpaquetes `src/gru/`, `src/deepar/` y `src/mlp/`.
* `notebooks/`: flujo completo desde EDA (`01`–`04b`), MLP (`05`–`06`), DeepAR (`07`–`08b`) hasta GRU Global (`09`–`09b`).
* `results/` y `figures/`: métricas pareadas, tablas Q1–Q4 y figuras de evaluación.
* `app_pronostico_flota.html`: visor interactivo autocontenido (GRU Ensamble, GRU Mejor Semilla, DeepAR Optimizado, GLM Específico y MLP Ensamble).
* `docs/NOTAS_TECNICAS_MODULO1.md` (espejado en `reporte/modulo1_demanda.md`): informe técnico completo con fundamentación matemática, cacería de la alucinación, ética, uso de IA y bibliografía APA 7.ª ed.

---

## 3. Ejecución y Reproducibilidad

Desde la raíz del repositorio:

```bash
# 1. Instalar dependencias fijadas
python -m pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas unitarias (23 OK, 5 opcionales de Optuna)
python -m unittest discover -s modulo1_demanda/tests -p "test_*.py" -v

# 3. Demo rápido de entrenamiento GRU (< 20 segundos en CPU)
python -m modulo1_demanda.src.gru.train --config modulo1_demanda/configs/gru_demo.yaml

# 4. Regenerar respuestas cuantitativas Q1–Q4 y gráficas de negocio
python -m modulo1_demanda.src.preguntas_negocio

# 5. Lanzar la aplicación Streamlit integrada
streamlit run app/Inicio.py
```

### Datos: qué está en GitHub y qué no

```
datos.gov.co ──extract_data.py──► data/raw/operacion_pasajeros.parquet   (≈203 MB, NO está en GitHub)
                                          │
                                   build_dataset.py
                                          ▼
                              data/processed/series_diarias.parquet      (≈6,8 MB, SÍ está en GitHub)
                              + rutas.csv, calendario_diario.csv, festivos.csv, divipola.csv
                                          │
                     MLP, GRU, DeepAR, modelos de referencia, predict.py, app
```

* **Para entrenar, predecir o usar la app basta con clonar el repositorio**: todo lo que va después de `build_dataset.py` lee `data/processed/`, que sí está versionado.
* **El archivo crudo solo hace falta** para `src/extract_data.py`, `src/build_dataset.py` y los notebooks `01_extraccion_y_exploracion` y `02_familiarizacion_y_filtros`. No se sube porque GitHub rechaza archivos de más de 100 MB; el `.gitignore` excluye `modulo*/data/raw/*`.
* **Cómo obtenerlo:** descargarlo de nuevo con `python modulo1_demanda/src/extract_data.py` (conjunto `eh75-8ah6` de datos.gov.co) o pedir la copia del equipo y ponerla en `data/raw/`.
* **Advertencia de reproducibilidad:** el conjunto de datos.gov.co se sigue actualizando. Una descarga nueva puede traer fechas posteriores a las del informe, y al correr `build_dataset.py` se sobrescribiría `series_diarias.parquet` con otros datos. Para reproducir los resultados publicados, usar el `data/processed/` del repositorio y no regenerarlo.

Para detalles específicos de cada arquitectura neuronal, véanse [README_MLP.md](README_MLP.md), [README_DEEPAR.md](README_DEEPAR.md) y [docs/NOTAS_TECNICAS_MODULO1.md](docs/NOTAS_TECNICAS_MODULO1.md).
