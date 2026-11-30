# Notas Técnicas del Módulo 1 — Pronóstico de Demanda y Planeación de la Operación

**Proyecto:** Trabajo 3 — Redes Neuronales (Sistema Inteligente para Transporte Intermunicipal)  
**Última actualización:** 28 de noviembre de 2026  
**Estado del conjunto de datos:** **Definitivo y congelado** (`853` rutas activas, `1,294,001` filas diarias válidas)

---

## 1. Extracción y Fuentes Primarias de Datos

El Módulo 1 integra tres fuentes oficiales de Colombia, todas trazables y reproducibles mediante scripts en `modulo1_demanda/src/`:

1. **Operación de pasajeros y despachos por carretera (Superintendencia de Transporte — `datos.gov.co`, dataset `eh75-8ah6`):**
   * Descargada en formato Parquet (`data/raw/operacion_pasajeros.parquet`) mediante `src/extract_data.py`.
   * Registra fecha de despacho, terminal, municipios de origen y destino (código DIVIPOLA), tipo de despacho (`ORIGEN` vs. `TRANSITO`), clase de vehículo, número de despachos y pasajeros transportados.
2. **Catálogo Geográfico DIVIPOLA (DANE — `datos.gov.co`, dataset `gdxc-w37w`):**
   * Descargado en `data/processed/divipola.csv` mediante `src/eda_utils.py`.
   * Provee nombres oficiales de municipios/departamentos y coordenadas WGS84 para calcular distancia geodésica (`dist_linea_recta_km`) y habilitar el mapa interactivo.
3. **Calendario y Variables Exógenas Deterministas (`src/calendario.py`):**
   * **Festivos oficiales (2021–2027):** generados por algoritmo desde la **Ley 51 de 1983 (Ley Emiliani)** y cálculo gregoriano de Pascua (`data/processed/festivos.csv`, 125 fechas únicas; consolidando el `2025-06-30` donde coincidieron *Sagrado Corazón de Jesús* y *San Pedro y San Pablo*).
   * **Semana de receso escolar de octubre:** **Decreto 1373 de 2007** (MinEducación).
   * Todas las variables de calendario (`sin/cos` semanal y anual, fin de semana, festivo, víspera, puente, Semana Santa, receso escolar, temporadas) se conocen con $\ge 30$ días de anticipación (**cero fuga de información**).
4. **Parámetros Operativos y Normativa (`configs/operacion.yaml`):**
   * Capacidades nominales (`BUS=40`, `BUSETA=28`, `MICROBUS=16`) y costos diarios en COP.
   * **Jornada laboral ordinaria:** Código Sustantivo del Trabajo, **Art. 161**, modificado por la **Ley 2101 de 2021** (Arts. 2 y 3) y la **Ley 2466 de 2025 (Art. 11)** (42 h/semana desde el 15 de julio de 2026; 8 h/día ordinarias; descanso semanal CST Art. 172; vacaciones CST Art. 186).
   * **Límite operativo de conducción efectiva y fatiga:** separado de la jornada laboral y referenciado al **PESV (Resolución 40595 de 2022, MinTransporte)**.

---

## 2. Decisiones sobre el Conjunto de Datos Final (`src/build_dataset.py`)

A partir de la auditoría de calidad y el EDA (`notebooks/01` a `04b`), se congelaron las siguientes reglas de construcción del dataset final:

| Decisión | Regla aplicada | Justificación técnica |
|---|---|---|
| **Separación `ORIGEN` vs. `TRANSITO`** | La variable objetivo es `pasajeros_origen` (despachos tipo `ORIGEN`). `pasajeros_transito` se conserva como covariable histórica. | Evita el doble conteo de buses que pasan por terminales intermedias. |
| **Tres bloques continuos válidos** | `B1_2021_2023` (`2021-01-01`–`2023-12-31`), `B2_2025` (`2025-01-01`–`2025-11-29`) y `B3_2026` (`2026-01-01`–`2026-03-30`). | Excluye el hueco estructural de 2024 (~99% faltante), el corte de dic-2025 y el mes parcial abr-2026, sin cruzar fronteras de bloque al calcular rezagos o ventanas. |
| **Selección de rutas estrictamente pre-test** | $\ge 500$ días `ORIGEN` y media $\ge 25$ pax/día en `B1`, más $\ge 180$ días `ORIGEN` en `2025-01-01..2025-09-30` (antes de abrir `W1`). | Elimina cualquier fuga de información del periodo de prueba (previamente se usaba ene–mar 2026, que contaminaba con `W3`). Universo final: **853 rutas** (`238` con par de regreso exacto). |
| **Exclusión de auto-bucles** | Se excluyen rutas con `divipola_origen == divipola_destino`. | Elimina 5 rutas con distancia `0.0 km` (Pitalito, Valledupar, Apartadó, Neiva, Montería) que corrompían el conteo de pares bidireccionales. |
| **Exclusión de 5 anomalías DIVIPOLA** | Excluidas: `76001_47570` (Cali→Puebloviejo), `76001_08141` (Cali→Candelaria Atl.), `76001_70713` (Cali→San Onofre), `41298_08078` (Garzón→Baranoa), `41298_08433` (Garzón→Malambo). | Errores de homonimia/codificación municipal: trayectos de 712–968 km servidos masivamente en camioneta/microbús con 6–11 pax/despacho. |
| **Días sin registro vs. ceros anómalos** | `pasajeros_origen` preserva `NULL` cuando `dia_sin_registro_origen == 1`, y se marca `dia_anomalo_cero_pax = 1` cuando `despachos_origen > 0` y `pasajeros_origen == 0`. | Evita evaluar ausencias de reporte como demanda cero (ej. caída de transmisión de Medellín del 17–30 mar 2026 y Bogotá el 12 mar 2026, donde se reportaron miles de despachos con 0 pasajeros). |

### Gráficos clave del EDA y diagnóstico de datos
* Cobertura mensual y hueco estructural 2024: `figures/eda_01_cobertura_mensual.png`
* Validación de hipótesis de calendario (fines de semana, festivos, puentes, temporadas): `figures/eda_07_hipotesis_demanda.png`
* Descomposición STL y autocorrelación (ACF/PACF hasta 42 días): `figures/eda_08_descomposicion_stl_bog_cali.png`, `figures/eda_09_acf_pacf.png`
* Diagnóstico de error acumulado por ruta y Pareto: `figures/diag_01_top20_error_acumulado.png`, `figures/diag_02_top6_error_acumulado_series.png`

---

## 3. Protocolo de Evaluación Temporal (Sin Fuga)

Todos los modelos (Ingenuo, GLM, MLP y GRU) comparten exactamente las mismas fronteras temporales:

```mermaid
flowchart LR
    T1["Train B1<br/>2021-01-01 a 2023-12-31"] --> H1["Hueco 2024<br/>(Excluido)"]
    H1 --> T2["Train B2<br/>2025-01-01 a 2025-07-31"]
    T2 --> V["Validación<br/>2025-08-01 a 2025-09-30<br/>(Hiperparámetros, Early Stopping, Calibración)"]
    V --> W1["Test W1 (30d)<br/>2025-10-01 a 2025-10-30<br/>(Receso escolar)"]
    W1 --> W2["Test W2 (30d)<br/>2025-10-31 a 2025-11-29<br/>(Puentes nov)"]
    W2 --> H2["Dic 2025<br/>(Corte)"]
    H2 --> W3["Test W3 (30d)<br/>2026-03-01 a 2026-03-30<br/>(Operación reciente)"]
```

* **Regla de evaluación sobre observaciones válidas:** las métricas (`MAE`, `RMSE`, `MASE`, `Pinball Loss`, `Cobertura IC80/IC90`) se calculan exclusivamente sobre días con reporte válido (`dia_sin_registro_origen == 0` y `dia_anomalo_cero_pax == 0`). En los modelos neuronales basados en ventanas (`MLP` y `GRU`), se descarta cualquier ventana cuyo horizonte futuro de 30 días contenga al menos un día sin reporte válido.

---

## 4. Modelos Implementados: Teoría y Arquitectura

### 4.1. Línea Base — Ingenuo Estacional (`src/modelos_referencia.py`)
Para cada horizonte $h \in \{1,\dots,30\}$, proyecta el valor observado más reciente del mismo día de la semana disponible en el origen $t$:
$$\hat{y}_{r,t+h} = y_{r,\, t+h - 7\lceil h/7 \rceil}$$
Sirve como cota mínima de desempeño y define el denominador del **MASE** sobre entrenamiento ($\text{MAE}_{\text{naive, train}}$ con rezago `lag_7`).

---

### 4.2. Modelos de Referencia — GLM Poisson Global y Específico por Ruta (`src/modelos_referencia.py`)
La demanda diaria de pasajeros es una variable de conteo no negativo ($y \ge 0$) con asimetría positiva y sobredispersión. Se ajusta una regresión de Poisson con enlace logarítmico y regularización $L_2$:
$$\log \mathbb{E}[y_{r,t+h} \mid \mathbf{x}_{r,t+h}] = \beta_0 + \mathbf{w}^\top \mathbf{x}_{r,t+h}, \qquad \min_{\beta_0,\mathbf{w}} \frac{1}{N}\sum_{i=1}^N \left(\hat{\mu}_i - y_i \log \hat{\mu}_i\right) + \frac{\alpha}{2}\|\mathbf{w}\|_2^2$$
* **Predictores estrictamente causales:** rezagos $\ge 30$ días (`log_lag_35..56`), medias/desviaciones móviles rezagadas 30 días (`log_roll7_lag30`, `log_roll28_lag30`, `log_std28_lag30`, `log_transito_roll28_lag30`), armónicos `sin/cos` semanal y anual, indicadores de calendario y día de semana/mes.
* **Variante Global:** 1 modelo único para las 853 rutas (one-hot de `ruta_id` + coeficientes compartidos, $\alpha = 10^{-3}$).
* **Variante Específica (ganador de referencia):** 1 modelo independiente por cada una de las 853 rutas ($\alpha = 0.2$, `max_iter=1000`, 100% convergido).
* **Intervalos probabilísticos:** calibración empírica de residuos estandarizados en escala `log1p` normalizados por la dispersión histórica de cada ruta (estimada en `train`), agrupados por tercil de volumen con corrección de muestra finita en `val`.

---

### 4.3. Red Neuronal 1 — MLP Global con Rezagos y Cuantiles (`src/mlp/model.py`)
Modelo global de aprendizaje profundo que aprende representaciones compartidas entre todas las rutas usando una ventana histórica fija de $W = 56$ días y entrega directamente los 6 cuantiles para los 30 días futuros:

```mermaid
flowchart TD
    A["Historia X_hist<br/>[B, 56, 4]<br/>(pax_origen, pax_transito,<br/>sin_reg_origen, sin_reg_transito)"] --> F["Flatten<br/>[B, 224]"]
    B["Estáticas X_static<br/>[B, 1]<br/>(log1p dist_km)"] --> C["Concatenar<br/>[B, 241]"]
    R["ID Ruta<br/>[B]"] --> E["nn.Embedding<br/>(n_rutas → 16)"] --> C
    F --> C
    C --> L1["Linear(241 → 512) + ReLU + Dropout(0.20)"]
    L1 --> L2["Linear(512 → 256) + ReLU + Dropout(0.20)"]
    L2 --> L3["Linear(256 → 128) + ReLU + Dropout(0.20)"]
    L3 --> H["Linear(128 → 6 × 30)<br/>Reshape [B, 6, 30]"]
    H --> M["Monotonía por construcción:<br/>q_0 libre, q_k = q_{k-1} + softplus(Δ_k)"]
    M --> O["Cuantiles [B, 6, 30]<br/>(P05, P10, P50, P75, P90, P95)"]
```

* **Función de pérdida:** *Pinball Loss* (pérdida cuantílica) sobre el objetivo estandarizado `log1p`:
$$\mathcal{L}_{\text{pinball}}(y, \hat{q}_\tau) = \max\big(\tau(y - \hat{q}_\tau),\; (\tau - 1)(y - \hat{q}_\tau)\big)$$
* **Parámetros entrenables:** `324,852` (con `n_routes=844` en la corrida previa; se actualizará al reentrenar sobre las 853 rutas limpias).
* **Fortaleza y limitación clave:** logra excelente cobertura empírica (`IC80 ≈ 83%`, `IC90 ≈ 90.6%`), pero **no recibe covariables futuras de calendario**, lo que limita su precisión puntual en festivos y cambios de día de semana.
* **Figuras existentes:** `figures/mlp/arquitectura_detallada.png`, `figures/mlp/curvas_entrenamiento.png`, `figures/mlp/variabilidad_mae_30_semillas.png`.

---

### 4.4. Red Neuronal 2 — GRU Global Encoder–Decoder con Covariables Futuras (`src/gru/model.py`)
Para superar la limitación del MLP sin perder la capacidad de aprendizaje global entre rutas, se diseñó `GRUGlobalCuantiles`:

```mermaid
flowchart TD
    R["ID Ruta [B]"] --> E["nn.Embedding<br/>(853 → 16)"]
    S["Estáticas [B, 1]<br/>(log1p dist_km)"] --> CTX["Contexto Ruta [B, 17]"]
    E --> CTX

    XH["Historia X_hist [B, 56, 5]<br/>(pax_origen, pax_transito,<br/>flags ausencia/anomalía)"] --> ENC_IN["Concatenar con Contexto<br/>en cada paso t-55..t<br/>[B, 56, 22]"]
    CTX --> ENC_IN
    ENC_IN --> ENC["Encoder GRU<br/>2 capas · hidden=128 · dropout=0.20"]
    ENC --> HN["Estado oculto final h_T<br/>[2, B, 128]"]

    XF["Futuro Calendario X_fut [B, 30, 12]<br/>(sin/cos sem & año, fin_sem,<br/>festivo, víspera, puente,<br/>Semana Santa, receso, temporadas)"] --> DEC_IN["Concatenar con Contexto<br/>en cada paso t+1..t+30<br/>[B, 30, 29]"]
    CTX --> DEC_IN
    HN --> DEC["Decoder GRU<br/>2 capas · hidden=128 · dropout=0.20"]
    DEC_IN --> DEC
    DEC --> NORM["LayerNorm(128) + Dropout(0.20) + Linear(128 → 6)"]
    NORM --> MON["Monotonía: softplus + cumsum"]
    MON --> OUT["Cuantiles [B, 6, 30]<br/>(P05, P10, P50, P75, P90, P95)"]
```

* **Por qué GRU:** las unidades recurrentes con compuertas (*reset* $r_t$ y *update* $z_t$) modelan dependencias secuenciales y memoria de corto/mediano plazo con menos parámetros que una LSTM, evitando desvanecimiento de gradiente:
$$z_t = \sigma(W_z x_t + U_z h_{t-1}), \quad r_t = \sigma(W_r x_t + U_r h_{t-1}), \quad \tilde{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1})), \quad h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$
* **Ventaja sobre el MLP:** inyecta las **12 covariables deterministas de calendario futuro** paso a paso en el *Decoder*, logrando con la configuración ganadora (`gru_h128_l1_d15_lr1e3`, 1 capa) apenas **134,038 parámetros** (menos de la mitad que los 324,852 del MLP).

![Arquitectura GRU Global Encoder–Decoder](../figures/gru/arquitectura_gru.png)
* **Protocolo de optimización (`configs/gru_search.yaml` + `notebooks/07b_gru_colab_gpu.ipynb`):**
  1. Búsqueda sistemática de **8 configuraciones** (`hidden_size` $\in \{64, 128, 192, 256\}$, `num_layers` $\in \{1, 2\}$, `dropout` $\in \{0.10, 0.15, 0.20, 0.25, 0.30\}$, `lr` $\in \{10^{-3}, 5\times 10^{-4}\}$) usando 1 semilla fija sobre validación (`ago–sep 2025`).
  2. Entrenamiento final con **30 semillas** (`42..71`) de la configuración ganadora en **Google Colab GPU T4**.

---

## 5. Desempeño Actual de los Modelos

### 5.1. Modelos de Referencia sobre el Dataset Final Definitivo (853 rutas, 73,495 obs. válidas en W1+W2+W3)

| Modelo | Segmento | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% | IC 90% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Ingenuo Estacional** | Global (días 1–30) | 65.98 | 167.88 | 1.0315 | — | — | — | — |
| **GLM Poisson Global** | Global (días 1–30) | 62.00 | 153.59 | 0.9693 | 31.00 | 18.42 | 77.22% | 87.71% |
| **GLM Poisson Específico (por ruta)** | Global (días 1–30) | **56.87** | **139.12** | **0.8891** | **28.44** | **15.96** | 76.75% | 87.66% |
| GLM Poisson Específico | Horizonte días 1–7 | 62.69 | 146.80 | 0.9801 | 31.34 | 16.47 | 74.14% | 85.10% |
| GLM Poisson Específico | Horizonte días 8–14 | 56.50 | 137.50 | 0.8834 | 28.25 | 16.48 | 77.36% | 88.45% |
| GLM Poisson Específico | Horizonte días 15–30 | 54.40 | 136.24 | 0.8505 | 27.20 | 15.50 | 77.65% | 88.47% |

### 5.2. Búsqueda de Hiperparámetros de la GRU Global (8 configuraciones en GPU CUDA, Validación `ago–sep 2025`, semilla 42)

| Configuración | `hidden` | Capas | Dropout | LR | Embed | # Parámetros | Mejor Época | Val Pinball (std) | Val MAE | Val IC90 | Tiempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gru_h128_l1_d15_lr1e3` (Ganadora)** | **128** | **1** | **0.15** | **0.0010** | **16** | **134,038** | **26** | **0.05234** | **49.90** | **88.58%** | **148.2** |
| `gru_h256_l2_d30_lr5e4` | 256 | 2 | 0.30 | 0.0005 | 24 | 1,259,678 | 23 | 0.05256 | 49.92 | 87.46% | 457.6 |
| `gru_h192_l2_d25_lr1e3` | 192 | 2 | 0.25 | 0.0010 | 24 | 728,670 | 15 | 0.05258 | 51.18 | 87.45% | 721.2 |
| `gru_h128_l2_d20_lr1e3` | 128 | 2 | 0.20 | 0.0010 | 16 | 332,182 | 21 | 0.05262 | 50.37 | 88.08% | 185.6 |
| `gru_h128_l2_d30_lr1e3` | 128 | 2 | 0.30 | 0.0010 | 16 | 332,182 | 25 | 0.05299 | 50.62 | 88.33% | 204.9 |
| `gru_h128_l2_d20_lr5e4` | 128 | 2 | 0.20 | 0.0005 | 16 | 332,182 | 30 | 0.05300 | 50.08 | 87.64% | 205.3 |
| `gru_h64_l1_d10_lr1e3` | 64 | 1 | 0.10 | 0.0010 | 16 | 49,238 | 27 | 0.05303 | 51.05 | 89.71% | 131.3 |
| `gru_h64_l2_d20_lr1e3` | 64 | 2 | 0.20 | 0.0010 | 16 | 99,158 | 30 | 0.05315 | 50.51 | 88.81% | 150.0 |

* **Hallazgo clave de parsimonia:** la arquitectura de **1 sola capa GRU** (`hidden=128`, `134,038` parámetros) superó en pérdida de validación y MAE a configuraciones hasta **9.4× más grandes** (`1.26M` parámetros), entrenando en un tercio del tiempo.

![Búsqueda de hiperparámetros GRU](../figures/gru/busqueda_hiperparametros_gru.png)

### 5.3. Estabilidad entre 30 Semillas (`42..71`) sobre el Dataset Final Definitivo (58,680 obs. válidas en GPU CUDA)

| Modelo (30 semillas) | # Params | MAE (media ± sd) | MAE [min – max] | RMSE (media ± sd) | Pinball P90 (media ± sd) | IC 80% | IC 90% | Tiempo total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP Global (reentrenado 853 rutas)** | ~325k | 76.13 ± 1.85 | [72.08 – 80.31] | 178.49 ± 5.09 | 20.81 ± 0.63 | 80.94 ± 1.07% | 89.16 ± 0.74% | GPU CUDA |
| **GRU Global (`gru_h128_l1_d15_lr1e3`)** | **134,038** | **54.41 ± 0.65** | **[52.87 – 55.92]** | **126.44 ± 1.58** | **13.76 ± 0.27** | **78.45 ± 0.97%** | **87.36 ± 0.68%** | **103.5 min** (`205s`/sem.) |

* **Estabilidad sobresaliente:** la GRU presenta casi **3× menor desviación estándar** entre semillas (`±0.65` vs `±1.85` del MLP), y **incluso su peor semilla individual (`55.92`) supera holgadamente al GLM Específico (`60.38`)**.

![Curvas de aprendizaje GRU (30 semillas)](../figures/gru/curvas_entrenamiento_gru.png)

---

## 6. Comparación Final Integrada (Muestra Triple Pareada Exacta: 58,590 obs., 808 rutas)

Todas las cifras siguientes se evaluaron sobre exactamente las mismas **58,590 observaciones válidas** (intersección 1:1 de `Ingenuo`, `GLM`, `MLP reentrenado` y `GRU`, con valores reales idénticos y denominador `MASE` de entrenamiento `lag_7 = 63.9633` pax):

| Modelo | Tipo | # Params | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% (Anchura) | IC 90% (Anchura) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional | Base | 0 | 69.81 | 166.70 | 1.0914 | — | — | — | — |
| GLM Poisson Global | Referencia | ~900 | 65.57 | 153.17 | 1.0252 | — | — | — | — |
| GLM Poisson Específico (por ruta) | Referencia | ~32,400 | 60.38 | 139.42 | 0.9440 | 30.19 | 16.42 | 77.40% (182.2) | 88.14% (257.0) |
| MLP Global Ensamble (30 sem.) | DL Denso | ~325,000 | 73.71 | 174.44 | 1.1523 | 36.85 | 19.54 | 82.80% (214.3) | 90.51% (324.8) |
| **GRU Global Ensamble (30 sem.)** | **DL Secuencial** | **134,038** | **51.41** | **121.20** | **0.8037** | **25.70** | **12.82** | **80.60% (158.1)** | **88.87% (216.3)** |

### 6.1. Desglose por Ventana de Prueba y Bloque de Horizonte (Muestra Triple Pareada)

| Dimensión | Segmento | GLM Específico (MAE / P90) | MLP Ensamble (MAE / P90) | **GRU Ensamble (MAE / P90 / IC90)** |
|---|---|---:|---:|---:|
| **Ventana** | `W1_Oct2025_Receso` | 58.49 / 16.00 | 67.25 / 18.59 | **48.39 / 11.82 / 89.21%** |
| **Ventana** | `W2_Nov2025_Puentes` | 62.69 / 16.63 | 64.67 / 15.75 | **51.74 / 12.13 / 88.32%** |
| **Ventana** | `W3_Mar2026_Reciente` | 60.05 / 16.76 | 96.30 / 26.30 | **55.57 / 15.32 / 89.13%** |
| **Horizonte** | Días 1–7 | 69.54 / 17.55 | 81.78 / 18.95 | **63.50 / 15.52 / 83.41%** |
| **Horizonte** | Días 8–14 | 60.28 / 17.27 | 79.97 / 22.95 | **49.33 / 12.18 / 90.82%** |
| **Horizonte** | Días 15–30 | 56.43 / 15.55 | 67.45 / 18.30 | **47.04 / 11.92 / 90.41%** |

### 6.2. Síntesis de Hallazgos Clave
1. **Ganador indiscutible (`GRU Global Encoder–Decoder`):** reduce el MAE en **-14.9%** frente al GLM Específico (`51.41` vs `60.38`), **-30.3%** frente al MLP (`73.71`) y **-26.4%** frente al Ingenuo (`69.81`), alcanzando un **MASE de `0.8037`**.
2. **Superioridad operativa en el cuantil `P90` (planeación de flota):** reduce la pérdida *Pinball P90* en **-21.9%** frente al GLM (`12.82` vs `16.42`) y **-34.4%** frente al MLP (`19.54`), logrando simultáneamente **mejor cobertura (`IC80 = 80.6%`, `IC90 = 88.9%`) con bandas mucho más estrechas y precisas** (`216.3` vs `257.0` del GLM y `324.8` del MLP).
3. **Dominancia generalizada a nivel de ruta:** la GRU supera al GLM Específico en **675 de 808 rutas (83.5%)** y al MLP en **725 de 808 rutas (89.7%)**.
4. **Confirmación empírica del valor de las covariables futuras de calendario:** el contraste más revelador ocurre en `W3_Mar2026_Reciente` (que incluye puente de San José y Semana Santa): sin calendario futuro, el MLP se degrada a `MAE = 96.30` (`MASE = 1.51`), mientras la GRU con las 12 covariables deterministas de calendario en el *Decoder* mantiene `MAE = 55.57` (`MASE = 0.87`) y `IC90 = 89.13%`.

### 6.3. Gráficos Comparativos Finales

![Diagramas de caja de 30 semillas (MLP vs GRU vs GLM)](../figures/gru/comparacion_boxplots_30_semillas.png)

![Comparación de MAE por ventana y bloque de horizonte](../figures/gru/comparacion_ventana_horizonte_glm_mlp_gru.png)

![Ejemplos de pronóstico a 30 días en rutas principales (W1 y W3)](../figures/gru/comparacion_rutas_ejemplo_glm_mlp_gru.png)

---

## 7. Cacería de la Alucinación (Hallazgos Documentados del Módulo 1)

Durante la auditoría técnica y normativa del Módulo 1 se detectaron y corrigieron **dos errores concretos** originados en generaciones previas de código/configuración asistidas por IA:

### Caso 1 — Cita normativa incorrecta sobre jornada de conductores (`configs/operacion.yaml`)
* **Qué decía el archivo original:** citaba la **Resolución 1223 de 2014** del Ministerio de Transporte como respaldo legal del límite diario de 8 horas de conducción/jornada para conductores de transporte intermunicipal de pasajeros, mezclando además jornada laboral ordinaria con límites de conducción efectiva.
* **Verificación en fuente primaria:** los artículos 1 y 2 de la **Resolución 1223 de 2014** establecen que su objeto y ámbito de aplicación se limitan exclusivamente al *curso básico obligatorio de capacitación para conductores de vehículos de carga que transportan mercancías peligrosas*; no regula la jornada laboral de transporte de pasajeros.
* **Corrección aplicada:** se eliminó la cita a la Resolución 1223 de 2014 en `configs/operacion.yaml`, se citó la normativa laboral vigente (**Código Sustantivo del Trabajo, Art. 161**, modificado por la **Ley 2101 de 2021** y la **Ley 2466 de 2025, Art. 11** — 42 h/semana desde el 15 de julio de 2026 y 8 h/día ordinarias), y se separó en un bloque distinto la referencia operativa de seguridad vial y gestión de fatiga (**PESV, Resolución 40595 de 2022**).

### Caso 2 — Duplicación de fecha festiva (`2025-06-30`) y omisión en diccionario de festivos (`src/calendario.py` y `src/eda_utils.py`)
* **Qué ocurría:** en Colombia, por aplicación de la Ley 51 de 1983 (Ley Emiliani), en el año 2025 coincidieron exactamente el mismo lunes **30 de junio de 2025** dos festivos nacionales: *Sagrado Corazón de Jesús* y *San Pedro y San Pablo*.
  * En `src/calendario.py`, la función `festivos_colombia_anio(2025)` generaba **dos filas duplicadas con la misma fecha `2025-06-30`** en `data/processed/festivos.csv` (`126` filas en 2021–2027 en lugar de `125` fechas únicas), rompiendo la unicidad de clave por fecha al cruzar tablas.
  * Simultáneamente, en `src/eda_utils.py` (`FESTIVOS_COLOMBIA[2025]`), se había omitido *San Pedro y San Pablo*, listando solo 17 festivos en 2025 en lugar de consolidar ambos en la misma fecha.
* **Corrección aplicada:** en `src/calendario.py` se agruparon los festivos por fecha consolidando los nombres coincidentes en una sola fila (`2025-06-30`: `Sagrado Corazón de Jesús / San Pedro y San Pablo`), verificando `0` fechas duplicadas en `festivos.csv` (`125` filas únicas), y se alineó `FESTIVOS_COLOMBIA[2025]` en `src/eda_utils.py`.

---

## 8. Respuestas Cuantitativas a las 4 Preguntas de Negocio (`src/preguntas_negocio.py`)

Todos los cálculos siguientes consumen directamente [`configs/operacion.yaml`](../configs/operacion.yaml) y [`src/flota.py`](../src/flota.py) sobre la muestra triple pareada exacta (`58,590` obs., `808` rutas) y se reproducen con `python -m modulo1_demanda.src.preguntas_negocio`.

### Pregunta 1 — Dimensionamiento de flota y sensibilidad (±10%)
* **Formulación operativa:**
  $$\text{Despachos}_{r,t} = \left\lceil \frac{\hat{D}_{r,t}}{C \cdot \rho} \right\rceil, \qquad \text{Vueltas/día}_r = \frac{H_{\text{op}}}{T_{\text{ciclo},r}}, \qquad \text{Vehículos}_{r,t} = \left\lceil \frac{\text{Despachos}_{r,t}}{\text{Vueltas/día}_r} \right\rceil$$
  donde $C = 40$ sillas (`BUS`), $\rho = 0.80$ (ocupación objetivo), $H_{\text{op}} = 16\text{ h/día}$ y $T_{\text{ciclo},r} = 2\left(\frac{d_r \cdot 1.35}{55} + 1\right)$ (sin piso artificial de `0.5`, y con `dimensionar_corredor()` cuando se coordina el par Ida + Regreso).
* **Resultado en `W1` (oct 2025, 760 rutas válidas, GRU `P90`):** promedio de **`4,860.5` buses/día** (pico de **`6,865` buses**), con costo operativo estimado de **`$4,053.0 M COP/día`**.
* **Sensibilidad ante ±10%:**
  * Variar la **demanda en ±10%** modifica la flota en **`+8.74% / -8.82%`** (`±425` buses/día).
  * El parámetro operativo más influyente es la **ventana de horas de operación** (`-10%` → **`+10.25%`** buses, `+498` buses/día), seguido de la **ocupación objetivo / capacidad en sillas** (`-10%` → **`+9.71%`** buses) y el **tiempo de ciclo** (`+10%` → **`+9.20%`** buses).

![Flota y conductores diarios (30 días)](../figures/gru/negocio_01_flota_conductores_30d.png)

![Sensibilidad de la flota requerida](../figures/gru/negocio_02_sensibilidad_flota.png)

### Pregunta 2 — Dimensionamiento de conductores y normativa vigente
* **Formulación:**
  $$\text{Conductores}_{r,t} = \left\lceil \text{Vehículos}_{r,t} \cdot \frac{H_{\text{op}}}{J_{\max}} \cdot \frac{7}{D_{\text{sem}}} \cdot (1 + a) \right\rceil$$
  con $J_{\max} = 8\text{ h/día}$, $D_{\text{sem}} = 6\text{ días/semana}$ y $a = 8\%$ de reserva por vacaciones/incapacidades (**factor total: `2.52` conductores por bus**).
* **Normativa colombiana (fuentes primarias):** **Código Sustantivo del Trabajo, Art. 161**, modificado por la **Ley 2101 de 2021** (Arts. 2 y 3) y la **Ley 2466 de 2025 (Art. 11)** (jornada máxima ordinaria de 42 h/semana desde el 15 de julio de 2026 y 8 h/día; descanso semanal obligatorio CST Art. 172; vacaciones CST Art. 186). El límite operativo de conducción efectiva y gestión de fatiga se referencia por separado al **PESV (Resolución 40595 de 2022, MinTransporte)**.
* **Resultado (`W1`, GRU `P90`):** promedio de **`12,740.3` conductores/día** (pico **`17,781` conductores**).

### Pregunta 3 — Valor económico del pronóstico (GRU Global vs. GLM Específico e Ingenuo)

Evaluación sobre las **58,590 observaciones válidas de prueba** con los costos de `configs/operacion.yaml` (`$45,000 COP` por pasajero sin atender y `$480,000 COP` por vehículo-día ocioso):

| Política de planeación | Pax sin atender | % Demanda no atendida | Vehículos-día sobrantes | Costo no atendidos (M COP) | Costo ociosos (M COP) | **Costo total desajuste (M COP)** |
|---|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional (Puntual) | 2,203,262 | 12.42% | 19,944 | $99,146.8 | $9,573.1 | **$108,719.9** |
| GLM Específico — P50 | 1,650,202 | 9.30% | 24,395 | $74,259.1 | $11,709.6 | **$85,968.7** |
| GLM Específico — P90 | 338,805 | 1.91% | 84,727 | $15,246.2 | $40,669.0 | **$55,915.2** |
| GLM Específico — P95 | 180,651 | 1.02% | 119,034 | $8,129.3 | $57,136.3 | **$65,265.6** |
| GRU Global — P50 | 1,370,773 | 7.73% | 19,106 | $61,684.8 | $9,170.9 | **$70,855.7** |
| GRU Global — P75 | 569,668 | 3.21% | 41,014 | $25,635.1 | $19,686.7 | **$45,321.8** |
| **GRU Global — P90 (Óptimo)** | **230,202** | **1.30%** | **71,690** | **$10,359.1** | **$34,411.2** | **$44,770.3** |
| GRU Global — P95 | 126,663 | 0.71% | 95,878 | $5,699.8 | $46,021.4 | **$51,721.3** |

* **Conclusión operativa:** **sí conviene dimensionar con un cuantil alto (`P90`)** porque el costo de dejar pasajeros en terminal es muy asimétrico frente al costo de un bus adicional (`$45k/pax` × 32 sillas = `$1.44 M COP` vs. `$480k COP/bus-día`, razón ~3:1). Además, **la GRU Global justifica ampliamente su complejidad**: con `GRU P90` se ahorran **`$11,144.9 M COP` (-19.9%)** frente al mejor modelo de referencia (`GLM P90`) y **`$63,949.6 M COP` (-58.8%)** frente al Ingenuo Estacional, reduciendo simultáneamente **32.1% los pasajeros sin atender** y **15.4% los vehículos ociosos**.

![Valor económico del pronóstico en COP](../figures/gru/negocio_03_valor_pronostico_cop.png)

### Pregunta 4 — Temporada alta vs. semana normal y estrategia de flota

| Temporada alta evaluada | Buses/día normal | Buses/día pico | **Buses adicionales (prom. / pico máx.)** | **Conductores adicionales (prom. / pico máx.)** | Incremento |
|---|---:|---:|---:|---:|---:|
| **Semana de receso escolar (`W1`, oct 2025)** | 4,544.7 | 5,729.0 | **+1,184.3 / +2,320.3** | **+2,981.0 / +5,835.6** | **+26.1%** |
| **Puentes festivos (`W2`, nov 2025)** | 4,340.5 | 4,833.4 | **+492.9 / +1,009.5** | **+1,234.4 / +2,532.9** | **+11.4%** |

* **Recomendación estratégica:** sostener la **demanda base permanente** (~4,340–4,545 buses) con **flota propia**, y cubrir el pico estacional (+11.4% a +26.1%, concentrado en ~8 días/mes) mediante **arrendamiento temporal / convenios interempresariales de despacho** y turnos flexibles concertados dentro de la Ley 2466 de 2025, evitando inmovilizar capital en +1,184 a +2,320 buses que permanecerían ociosos el 73% del mes.

### Limitaciones del estudio
1. **Pasajeros en terminal vs. en vía:** la fuente SuperTransporte registra abordajes despachados desde terminal (`ORIGEN`), no pasajeros que abordan en carretera intermedia.
2. **Coordinación del sentido de regreso:** cada corredor tiene dos series (`A→B` y `B→A`); se implementó `dimensionar_corredor()` (`max(desp_ida, desp_regreso)`) para los 238 pares bidireccionales del catálogo, asumiendo ciclo simétrico en rutas sin par registrado.
3. **Demanda censurada por oferta:** en días de saturación extrema, el dato histórico registra pasajeros transportados (oferta limitada por sillas disponibles), no demanda no satisfecha.
