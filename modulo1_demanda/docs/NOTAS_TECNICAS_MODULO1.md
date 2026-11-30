# Informe Técnico del Módulo 1 — Pronóstico de Demanda y Planeación de la Operación

**Proyecto:** Trabajo 3 — Redes Neuronales (Sistema Inteligente para Transporte Intermunicipal de Pasajeros)  
**Última actualización:** 30 de noviembre de 2026  
**Estado del conjunto de datos:** Definitivo y congelado (`853` rutas activas, `238` con par bidireccional exacto, `1,294,001` filas diarias válidas)

---

## 1. Extracción y Fuentes Primarias de Datos

El Módulo 1 integra tres fuentes oficiales de Colombia y un archivo declarativo de parámetros operativos, todos trazables y reproducibles mediante scripts en `modulo1_demanda/src/`:

1. **Operación de pasajeros y despachos por carretera (Superintendencia de Transporte — `datos.gov.co`, dataset `eh75-8ah6`):** descargada en formato Parquet (`data/raw/operacion_pasajeros.parquet`) mediante `src/extract_data.py`. Registra fecha de despacho, terminal, municipios de origen y destino (código DIVIPOLA), tipo de despacho (`ORIGEN` vs. `TRANSITO`), clase de vehículo, número de despachos y pasajeros transportados.
2. **Catálogo Geográfico DIVIPOLA (DANE — `datos.gov.co`, dataset `gdxc-w37w`):** descargado en `data/processed/divipola.csv` mediante `src/eda_utils.py`. Provee nombres oficiales de municipios/departamentos y coordenadas geográficas WGS84 para calcular distancia geodésica (`dist_linea_recta_km`) y alimentar el mapa interactivo.
3. **Calendario y Variables Exógenas Deterministas (`src/calendario.py`):**
   * **Festivos oficiales (2021–2027):** generados algorítmicamente a partir de la **Ley 51 de 1983 (Ley Emiliani)** y el cálculo gregoriano de la Pascua (`data/processed/festivos.csv`, `125` fechas únicas tras consolidar el `2025-06-30`, donde coincidieron *Sagrado Corazón de Jesús* y *San Pedro y San Pablo*).
   * **Semana de receso escolar de octubre:** definida por el **Decreto 1373 de 2007** del Ministerio de Educación Nacional.
   * Todas las variables de calendario (`sin/cos` semanal y anual, fin de semana, festivo, víspera, puente, Semana Santa, receso escolar y temporadas) son deterministas y se conocen con $\ge 30$ días de anticipación (**cero fuga de información**).
4. **Parámetros Operativos y Normativa (`configs/operacion.yaml`):** concentra capacidades nominales (`BUS = 40`, `BUSETA = 28`, `MICROBUS = 16` sillas), costos diarios en COP, jornada laboral ordinaria bajo el **Código Sustantivo del Trabajo (CST, Art. 161)** modificado por la **Ley 2101 de 2021** y la **Ley 2466 de 2025 (Art. 11)** (42 h/semana desde el 15 de julio de 2026; 8 h/día ordinarias; descanso semanal CST Art. 172; vacaciones CST Art. 186) y gestión operativa de fatiga bajo el **PESV (Resolución 40595 de 2022, MinTransporte)**.

---

## 2. Decisiones sobre el Conjunto de Datos Final y Análisis Exploratorio (`src/build_dataset.py`)

A partir de la auditoría de calidad y el análisis exploratorio (`notebooks/01` a `04b`), se congelaron las reglas resumidas en la **Tabla 1**.

**Tabla 1.** *Reglas de depuración y congelamiento del conjunto de datos definitivo del Módulo 1.*  
*Fuente: elaboración propia a partir de `src/build_dataset.py` y datos abiertos de SuperTransporte (`eh75-8ah6`) y DANE (`gdxc-w37w`).*

| Decisión | Regla aplicada | Justificación técnica |
|---|---|---|
| **Separación `ORIGEN` vs. `TRANSITO`** | La variable objetivo es `pasajeros_origen` (despachos tipo `ORIGEN`); `pasajeros_transito` se conserva como covariable histórica. | Evita el doble conteo de vehículos que pasan por terminales intermedias. |
| **Tres bloques continuos válidos** | `B1_2021_2023` (`2021-01-01`–`2023-12-31`), `B2_2025` (`2025-01-01`–`2025-11-29`) y `B3_2026` (`2026-01-01`–`2026-03-30`). | Excluye el hueco estructural de 2024 (~99% faltante), el corte de dic-2025 y el mes parcial abr-2026, sin cruzar fronteras de bloque al calcular rezagos o ventanas. |
| **Selección de rutas estrictamente pre-test** | $\ge 500$ días `ORIGEN` y media $\ge 25$ pax/día en `B1`, más $\ge 180$ días `ORIGEN` en `2025-01-01..2025-09-30` (antes de abrir `W1`). | Elimina cualquier fuga de información del periodo de prueba. Universo final congelado: **853 rutas** (`238` con par de regreso exacto). |
| **Exclusión de auto-bucles** | Se excluyen rutas con `divipola_origen == divipola_destino`. | Elimina 5 rutas con distancia `0.0 km` (Pitalito, Valledupar, Apartadó, Neiva, Montería) que distorsionaban el conteo de pares bidireccionales. |
| **Exclusión de 5 anomalías DIVIPOLA** | Excluidas: `76001_47570` (Cali→Puebloviejo), `76001_08141` (Cali→Candelaria Atl.), `76001_70713` (Cali→San Onofre), `41298_08078` (Garzón→Baranoa), `41298_08433` (Garzón→Malambo). | Errores de homonimia/codificación municipal: trayectos de 712–968 km servidos masivamente en camioneta/microbús con 6–11 pax/despacho. |
| **Días sin registro vs. ceros anómalos** | `pasajeros_origen` preserva `NULL` cuando `dia_sin_registro_origen == 1`, y se marca `dia_anomalo_cero_pax = 1` cuando `despachos_origen > 0` y `pasajeros_origen == 0`. | Evita evaluar fallas de transmisión como demanda cero (p. ej., caída de reporte en Medellín del 17–30 mar 2026 y Bogotá el 12 mar 2026). |

El diagnóstico exploratorio fundamentó las decisiones de modelado y calendario:
* La **Figura 1** muestra la cobertura mensual del registro histórico y confirma el hueco estructural de 2024 que obligó a segmentar el dataset en tres bloques continuos (`B1`, `B2`, `B3`).
* La **Figura 2** valida empíricamente las hipótesis de calendario: los fines de semana, festivos, vísperas, puentes festivos y temporadas altas (receso escolar y Semana Santa) inducen saltos sistemáticos de demanda que justifican incorporar covariables deterministas futuras.
* La **Figura 3** presenta la descomposición STL de la ruta representativa Bogotá–Cali y la **Figura 4** confirma mediante ACF/PACF (hasta 42 días) una fuerte periodicidad semanal (rezagos 7, 14, 21, 28) que sustenta la ventana histórica de 56 días ($8$ semanas).
* Finalmente, la **Figura 5** evidencia la concentración de Pareto del error acumulado en las rutas de mayor volumen, motivando la auditoría de anomalías DIVIPOLA y el enfoque de modelos globales capaces de compartir información entre rutas.

![Figura 1. Cobertura mensual de registros y hueco estructural de 2024](../figures/eda_01_cobertura_mensual.png)  
*Figura 1. Cobertura mensual de despachos `ORIGEN` en el histórico de SuperTransporte y delimitación de bloques continuos (`B1`, `B2`, `B3`). Fuente: elaboración propia con datos de SuperTransporte (`eh75-8ah6`).*

![Figura 2. Validación empírica de hipótesis de calendario](../figures/eda_07_hipotesis_demanda.png)  
*Figura 2. Impacto de fines de semana, festivos, puentes y temporadas en la demanda diaria de pasajeros. Fuente: elaboración propia.*

![Figura 3. Descomposición STL de la serie Bogotá–Cali](../figures/eda_08_descomposicion_stl_bog_cali.png)  
*Figura 3. Descomposición estacional-tendencia (STL) de pasajeros diarios en el corredor Bogotá–Cali. Fuente: elaboración propia.*

![Figura 4. Funciones de autocorrelación ACF y PACF](../figures/eda_09_acf_pacf.png)  
*Figura 4. Autocorrelación (ACF) y autocorrelación parcial (PACF) hasta 42 días, evidenciando armónicos semanales en múltiplos de 7 días. Fuente: elaboración propia.*

![Figura 5. Diagnóstico de Pareto del error acumulado por ruta](../figures/diag_01_top20_error_acumulado.png)  
*Figura 5. Top 20 rutas por contribución al error acumulado absoluto, base del diagnóstico de calidad y anomalías. Fuente: elaboración propia.*

---

## 3. Protocolo de Evaluación Temporal (Sin Fuga)

Todos los modelos (Ingenuo Estacional, GLM Poisson Global, GLM Poisson Específico, MLP Global, DeepAR Optimizado y GRU Global) comparten exactamente las mismas fronteras temporales sin solapamiento:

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

* **Regla de evaluación sobre observaciones válidas:** las métricas (`MAE`, `RMSE`, `MASE`, *Pinball Loss*, cobertura `IC80`/`IC90`) se calculan exclusivamente sobre días con reporte válido (`dia_sin_registro_origen == 0` y `dia_anomalo_cero_pax == 0`). En los modelos neuronales basados en ventanas (`MLP` y `GRU`), se descarta cualquier ventana cuyo horizonte futuro de 30 días contenga al menos un día sin reporte válido.

---

## 4. Fundamentación Matemática y Arquitecturas de los Modelos

### 4.0. Fundamentación Matemática Común de Redes Neuronales

Las arquitecturas neuronales implementadas en este módulo (`MLP Global` y `GRU Global`) comparten los siguientes fundamentos matemáticos:

1. **Neurona artificial y capa afín:** una capa densa transforma un vector de entrada $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$ mediante pesos $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, sesgo $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ y una función de activación no lineal $\phi$:
   $$\mathbf{h} = \phi(\mathbf{W}\mathbf{x} + \mathbf{b})$$
2. **Funciones de activación empleadas:**
   * **ReLU** (capas ocultas del MLP): $\text{ReLU}(z) = \max(0, z)$, evita saturación para $z > 0$ y reduce el desvanecimiento del gradiente.
   * **Sigmoide** (compuertas de actualización y reinicio en la GRU): $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$, pondera el flujo de memoria.
   * **Tangente hiperbólica** (estado candidato en la GRU): $\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} \in (-1, 1)$, centra las representaciones recurrentes.
   * **Softplus** (cabeza cuantílica monótona en MLP y GRU): $\text{softplus}(z) = \log(1 + e^{z}) > 0$, garantiza incrementos estrictamente positivos entre cuantiles consecutivos.
3. **Propagación hacia atrás (*Backpropagation*) y optimización:** dada una función de pérdida diferenciable $\mathcal{L}(\boldsymbol{\theta})$ (aquí, *Pinball Loss* promedio sobre cuantiles y horizontes), los gradientes $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ se calculan por la regla de la cadena (y *backpropagation through time* en la GRU) y los pesos se actualizan con **AdamW** (Loshchilov & Hutter, 2019), que desacopla el decaimiento de peso $L_2$ ($\lambda$) de los momentos adaptativos de primer y segundo orden:
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^{\odot 2}, \quad \boldsymbol{\theta}_t = (1 - \eta\lambda)\boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
4. **Regularización y control de estabilidad:** para evitar sobreajuste en las 853 series se combinan **Dropout** (Srivastava et al., 2014), decaimiento de peso (`weight_decay = 1e-4`), recorte de norma de gradiente (*gradient clipping* a `1.0`), planificación `ReduceLROnPlateau` y parada temprana (*early stopping*) sobre la pérdida cuantílica de validación (`ago–sep 2025`).

### 4.1. Línea Base — Ingenuo Estacional (`src/modelos_referencia.py`)
Para cada horizonte $h \in \{1,\dots,30\}$, proyecta el valor observado más reciente del mismo día de la semana disponible en el origen $t$:
$$\hat{y}_{r,t+h} = y_{r,\, t+h - 7\lceil h/7 \rceil}$$
Define la cota mínima de desempeño y el denominador del **MASE** (Hyndman & Koehler, 2006) sobre entrenamiento ($\text{MAE}_{\text{naive, train}} = 63.9633$ pax con rezago `lag_7`).

### 4.2. Modelos de Referencia — GLM Poisson Global y Específico por Ruta (`src/modelos_referencia.py`)
La demanda diaria de pasajeros es un conteo no negativo ($y \ge 0$) con asimetría positiva. Se ajusta un Modelo Lineal Generalizado de Poisson (McCullagh & Nelder, 1989) con enlace logarítmico y regularización $L_2$:
$$\log \mathbb{E}[y_{r,t+h} \mid \mathbf{x}_{r,t+h}] = \beta_0 + \mathbf{w}^\top \mathbf{x}_{r,t+h}, \qquad \min_{\beta_0,\mathbf{w}} \frac{1}{N}\sum_{i=1}^N \left(\hat{\mu}_i - y_i \log \hat{\mu}_i\right) + \frac{\alpha}{2}\|\mathbf{w}\|_2^2$$
* **Predictores estrictamente causales:** rezagos $\ge 30$ días (`log_lag_35..56`), medias/desviaciones móviles rezagadas 30 días, armónicos `sin/cos` semanal y anual, indicadores de calendario y día de semana/mes.
* **Variante Global:** 1 modelo único para las 853 rutas (one-hot de `ruta_id`, $\alpha = 10^{-3}$).
* **Variante Específica (ganador de referencia):** 1 modelo independiente por cada una de las 853 rutas ($\alpha = 0.2$, `max_iter = 1000`, 100% convergido).
* **Intervalos probabilísticos:** calibración empírica de residuos estandarizados en escala `log1p` normalizados por la dispersión histórica de cada ruta (estimada en `train`), agrupados por tercil de volumen con corrección de muestra finita en `val`.

### 4.3. Red Neuronal 1 — MLP Global con Rezagos y Cuantiles (`src/mlp/model.py`)
Modelo global de aprendizaje profundo que aprende representaciones compartidas entre las 853 rutas usando una ventana histórica fija de $W = 56$ días y entrega directamente los 6 cuantiles (`P05, P10, P50, P75, P90, P95`) para los 30 días futuros:

```mermaid
flowchart TD
    A["Historia X_hist<br/>[B, 56, 4]<br/>(pax_origen, pax_transito,<br/>sin_reg_origen, sin_reg_transito)"] --> F["Flatten<br/>[B, 224]"]
    B["Estáticas X_static<br/>[B, 1]<br/>(log1p dist_km)"] --> C["Concatenar<br/>[B, 241]"]
    R["ID Ruta<br/>[B]"] --> E["nn.Embedding<br/>(853 → 16)"] --> C
    F --> C
    C --> L1["Linear(241 → 512) + ReLU + Dropout(0.20)"]
    L1 --> L2["Linear(512 → 256) + ReLU + Dropout(0.20)"]
    L2 --> L3["Linear(256 → 128) + ReLU + Dropout(0.20)"]
    L3 --> H["Linear(128 → 6 × 30)<br/>Reshape [B, 6, 30]"]
    H --> M["Monotonía por construcción:<br/>q_0 libre, q_k = q_{k-1} + softplus(Δ_k)"]
    M --> O["Cuantiles [B, 6, 30]<br/>(P05, P10, P50, P75, P90, P95)"]
```

* **Función de pérdida:** *Pinball Loss* (Koenker & Bassett, 1978) sobre el objetivo estandarizado `log1p`:
  $$\mathcal{L}_{\text{pinball}}(y, \hat{q}_\tau) = \max\big(\tau(y - \hat{q}_\tau),\; (\tau - 1)(y - \hat{q}_\tau)\big)$$
* **Parámetros entrenables:** `324,996` (reentrenado con 30 semillas sobre el universo congelado de 853 rutas).
* **Fortaleza y limitación clave:** logra excelente cobertura empírica (`IC80 = 82.8%`, `IC90 = 90.5%`), pero **no recibe covariables futuras de calendario**, lo que limita su precisión puntual en festivos y cambios de día de semana.

### 4.4. Red Neuronal 2 — GRU Global Encoder–Decoder con Covariables Futuras (`src/gru/model.py`)
Para superar la limitación del MLP sin perder la capacidad de aprendizaje global entre rutas, se diseñó `GRUGlobalCuantiles` (arquitectura ganadora representada en la **Figura 6**):

```mermaid
flowchart TD
    R["ID Ruta [B]"] --> E["nn.Embedding<br/>(853 → 16)"]
    S["Estáticas [B, 1]<br/>(log1p dist_km)"] --> CTX["Contexto Ruta [B, 17]"]
    E --> CTX

    XH["Historia X_hist [B, 56, 5]<br/>(pax_origen, pax_transito,<br/>flags ausencia/anomalía)"] --> ENC_IN["Concatenar con Contexto<br/>en cada paso t-55..t<br/>[B, 56, 22]"]
    CTX --> ENC_IN
    ENC_IN --> ENC["Encoder GRU<br/>1 capa · hidden=128 · dropout=0.15"]
    ENC --> HN["Estado oculto final h_T<br/>[1, B, 128]"]

    XF["Futuro Calendario X_fut [B, 30, 12]<br/>(sin/cos sem & año, fin_sem,<br/>festivo, víspera, puente,<br/>Semana Santa, receso, temporadas)"] --> DEC_IN["Concatenar con Contexto<br/>en cada paso t+1..t+30<br/>[B, 30, 29]"]
    CTX --> DEC_IN
    HN --> DEC["Decoder GRU<br/>1 capa · hidden=128 · dropout=0.15"]
    DEC_IN --> DEC
    DEC --> NORM["LayerNorm(128) + Dropout(0.15) + Linear(128 → 6)"]
    NORM --> MON["Monotonía: softplus + cumsum"]
    MON --> OUT["Cuantiles [B, 6, 30]<br/>(P05, P10, P50, P75, P90, P95)"]
```

* **Ecuaciones de la celda GRU (Cho et al., 2014):** las compuertas de actualización ($z_t$) y reinicio ($r_t$) modelan dependencias secuenciales con menor costo paramétrico que una LSTM:
  $$z_t = \sigma(W_z x_t + U_z h_{t-1}), \quad r_t = \sigma(W_r x_t + U_r h_{t-1}), \quad \tilde{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1})), \quad h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$
* **Ventaja sobre el MLP:** inyecta las **12 covariables deterministas de calendario futuro** paso a paso en el *Decoder*, logrando con la configuración ganadora (`gru_h128_l1_d15_lr1e3`) apenas **134,038 parámetros** (2.4× menos parámetros que el MLP).
* **Protocolo de optimización (`configs/gru_search.yaml` + `notebooks/07b_gru_colab_gpu.ipynb`):** búsqueda sistemática de **8 configuraciones** en GPU CUDA sobre validación (`ago–sep 2025`), seguida de entrenamiento final con **30 semillas** (`42..71`).

![Figura 6. Arquitectura GRU Global Encoder–Decoder con salida cuantílica monótona](../figures/gru/arquitectura_gru.png)  
*Figura 6. Diagrama arquitectónico de `GRUGlobalCuantiles` (`134,038` parámetros en la configuración ganadora `gru_h128_l1_d15_lr1e3`). Fuente: elaboración propia.*

### 4.5. Red Neuronal 3 — DeepAR Probabilístico Autorregresivo (`src/deepar/model.py`)
Con el objetivo de contrastar la predicción directa de cuantiles (*multi-horizon Pinball Loss*) frente a un modelo probabilístico paramétrico autorregresivo estándar de la literatura, se implementó **DeepAR** (Salinas et al., 2020) con verosimilitud **Binomial Negativa** (adecuada para conteos sobredispersos de pasajeros diarios):
$$p(y_{r,t} \mid \mu_{r,t}, \alpha_{r,t}) = \frac{\Gamma\left(y_{r,t} + \alpha_{r,t}^{-1}\right)}{\Gamma(y_{r,t}+1)\,\Gamma(\alpha_{r,t}^{-1})} \left(\frac{1}{1+\alpha_{r,t}\mu_{r,t}}\right)^{\alpha_{r,t}^{-1}} \left(\frac{\alpha_{r,t}\mu_{r,t}}{1+\alpha_{r,t}\mu_{r,t}}\right)^{y_{r,t}}$$
donde en cada paso temporal $t$ una red LSTM/GRU condicionada por el *embedding* de la ruta, las variables estáticas y las covariables futuras de calendario estima $(\mu_{r,t}, \alpha_{r,t})$ mediante activaciones `softplus`, y durante la inferencia a 30 días realiza **muestreo Monte Carlo autorregresivo** (retroalimentando cada muestra simulada al siguiente paso temporal) para extraer los 6 cuantiles (`P05`–`P95`).

* **Optimización bayesiana (`Optuna TPE`, 12 ensayos en GPU CUDA sobre validación autorregresiva):** la configuración ganadora (`Ensayo #11`, `configs/deepar_optimizado.yaml`) seleccionó **1 sola capa recurrente**, `hidden_size = 64`, `embedding_dim = 32`, `dropout = 0.052`, `lr = 9.94e-4`, `weight_decay = 4.96e-5`, `batch_size = 256` y `grad_clip = 1.77`, totalizando apenas **85,954 parámetros entrenables** (pérdida *Pinball* promedio en validación autorregresiva: `14.97`, `Val MAE = 52.15`). Al igual que en la GRU, Optuna confirmó de forma independiente la superioridad de **1 capa recurrente** sobre arquitecturas de 2 capas (los 3 mejores ensayos usan `num_layers = 1`, `hidden_size = 64`).
* **Curvas de aprendizaje (30 semillas, `42..71`):** la **Figura 7** muestra la convergencia de la log-verosimilitud negativa (NLL) en entrenamiento y validación del ensamble DeepAR optimizado.

![Figura 7. Curvas de entrenamiento y validación de DeepAR Optimizado (30 semillas)](../figures/deepar_optimizado/curvas_entrenamiento.png)  
*Figura 7. Evolución de la pérdida NLL Binomial Negativa en entrenamiento y validación para las 30 semillas de DeepAR Optimizado (`85,954` parámetros). Fuente: elaboración propia.*

---

## 5. Desempeño de los Modelos y Optimización

### 5.1. Modelos de Referencia sobre el Dataset Final Definitivo

La **Tabla 2** presenta el desempeño de los modelos de referencia sobre la totalidad de observaciones válidas en prueba (`73,495` obs. en `W1 + W2 + W3`, `853` rutas).

**Tabla 2.** *Desempeño de los modelos de referencia sobre el conjunto de prueba completo (853 rutas, 73,495 obs. válidas).*  
*Fuente: elaboración propia (`results/metricas_referencia.csv`).*

| Modelo | Segmento | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% | IC 90% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Ingenuo Estacional** | Global (días 1–30) | 65.98 | 167.88 | 1.0315 | — | — | — | — |
| **GLM Poisson Global** | Global (días 1–30) | 62.00 | 153.59 | 0.9693 | 31.00 | 18.42 | 77.22% | 87.71% |
| **GLM Poisson Específico (por ruta)** | Global (días 1–30) | **56.87** | **139.12** | **0.8891** | **28.44** | **15.96** | 76.75% | 87.66% |
| GLM Poisson Específico | Horizonte días 1–7 | 62.69 | 146.80 | 0.9801 | 31.34 | 16.47 | 74.14% | 85.10% |
| GLM Poisson Específico | Horizonte días 8–14 | 56.50 | 137.50 | 0.8834 | 28.25 | 16.48 | 77.36% | 88.45% |
| GLM Poisson Específico | Horizonte días 15–30 | 54.40 | 136.24 | 0.8505 | 27.20 | 15.50 | 77.65% | 88.47% |

### 5.2. Búsqueda de Hiperparámetros de la GRU Global

La **Tabla 3** y la **Figura 8** resumen las 8 arquitecturas evaluadas en validación (`ago–sep 2025`, semilla `42`). Se confirma un hallazgo notable de **parsimonia**: la arquitectura de **1 sola capa GRU** (`hidden = 128`, `134,038` parámetros) superó en pérdida de validación (`0.05234`) y MAE (`49.90`) a configuraciones hasta **9.4× más grandes** (`1,259,678` parámetros), entrenando en un tercio del tiempo.

**Tabla 3.** *Búsqueda de hiperparámetros de `GRUGlobalCuantiles` en GPU CUDA sobre validación (`ago–sep 2025`, semilla 42).*  
*Fuente: elaboración propia (`results/gru/busqueda_hiperparametros.csv`).*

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

![Figura 8. Resultados de la búsqueda de hiperparámetros GRU](../figures/gru/busqueda_hiperparametros_gru.png)  
*Figura 8. Comparación de pérdida cuantílica en validación, tamaño paramétrico y tiempo de cómputo de las 8 configuraciones GRU evaluadas. Fuente: elaboración propia.*

### 5.3. Estabilidad entre 30 Semillas (`42..71`)

La **Tabla 4** reporta la variabilidad entre 30 semillas independientes (`58,680` obs. válidas en ventanas de 30 días) para los **tres modelos de aprendizaje profundo**. La GRU presenta **3× menor desviación estándar** entre semillas (`±0.65`) que tanto el MLP (`±1.85`) como DeepAR (`±1.95`), e incluso su peor semilla individual (`55.92`) supera holgadamente al GLM Específico (`60.38`) y a la mejor semilla de DeepAR (`57.46`). La **Figura 9** muestra la convergencia estable de las curvas de entrenamiento y validación de las 30 semillas de la GRU.

**Tabla 4.** *Estabilidad entre 30 semillas (`42..71`) de los tres modelos neuronales sobre el dataset definitivo (`58,680` obs. válidas).*  
*Fuente: elaboración propia (`results/mlp/metricas_semillas.csv`, `results/deepar_optimizado/metricas_semillas.csv` y `results/gru/metricas_semillas.csv`).*

| Modelo (30 semillas) | # Params | MAE (media ± sd) | MAE [min – max] | RMSE (media ± sd) | Pinball P90 (media ± sd) | IC 80% | IC 90% | Entorno |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MLP Global (reentrenado 853 rutas)** | 324,996 | 76.13 ± 1.85 | [72.08 – 80.31] | 178.49 ± 5.09 | 20.81 ± 0.63 | 80.94 ± 1.07% | 89.16 ± 0.74% | GPU CUDA |
| **DeepAR Optimizado (Optuna TPE)** | **85,954** | 61.36 ± 1.95 | [57.46 – 66.39] | 142.02 ± 4.62 | 15.78 ± 0.95 | 77.31 ± 1.37% | 86.26 ± 1.02% | GPU CUDA |
| **GRU Global (`gru_h128_l1_d15_lr1e3`)** | 134,038 | **54.41 ± 0.65** | **[52.87 – 55.92]** | **126.44 ± 1.58** | **13.76 ± 0.27** | **78.45 ± 0.97%** | **87.36 ± 0.68%** | GPU CUDA (`103.5 min`) |

![Figura 9. Curvas de entrenamiento y validación de la GRU Global (30 semillas)](../figures/gru/curvas_entrenamiento_gru.png)  
*Figura 9. Evolución de la pérdida *Pinball* en entrenamiento y validación a lo largo de las épocas para las 30 semillas de `GRUGlobalCuantiles`. Fuente: elaboración propia.*

---

## 6. Comparación Final Integrada (Muestra Pareada Exacta: 58,590 obs., 808 rutas)

Todas las cifras de las **Tablas 5 y 6** se evaluaron sobre exactamente las mismas **58,590 observaciones válidas** (intersección 1:1 de `Ingenuo`, `GLM`, `MLP reentrenado`, `DeepAR Optimizado` y `GRU`, con valores reales idénticos y denominador `MASE` de entrenamiento `lag_7 = 63.9633` pax).

**Tabla 5.** *Comparación final integrada de todos los modelos del Módulo 1 sobre la muestra pareada exacta (`58,590` obs., `808` rutas).*  
*Fuente: elaboración propia (`results/gru/comparacion_final_4modelos_modulo1.csv`).*

| Modelo | Tipo | # Params | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% (Anchura) | IC 90% (Anchura) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional | Base | 0 | 69.81 | 166.70 | 1.0914 | — | — | — | — |
| GLM Poisson Global | Referencia | ~900 | 65.57 | 153.17 | 1.0252 | — | — | — | — |
| GLM Poisson Específico (por ruta) | Referencia | ~32,400 | 60.38 | 139.42 | 0.9440 | 30.19 | 16.42 | 77.40% (182.2) | 88.14% (257.0) |
| MLP Global Ensamble (30 sem.) | DL Denso | 324,996 | 73.71 | 174.44 | 1.1523 | 36.85 | 19.54 | 82.80% (214.3) | 90.51% (324.8) |
| DeepAR Optimizado Ensamble (30 sem.) | DL Autorregresivo | 85,954 | 59.58 | 138.79 | 0.9315 | 29.79 | 14.69 | 78.45% (160.5) | 87.32% (206.4) |
| **GRU Global Ensamble (30 sem.)** | **DL Secuencial** | **134,038** | **51.41** | **121.20** | **0.8037** | **25.70** | **12.82** | **80.60% (158.1)** | **88.87% (216.3)** |

**Tabla 6.** *Desglose por ventana de prueba y bloque de horizonte sobre la muestra pareada exacta (`58,590` obs.).*  
*Fuente: elaboración propia (`results/gru/comparacion_final_4modelos_modulo1.csv`).*

| Dimensión | Segmento | GLM Específico (MAE / P90) | MLP Ensamble (MAE / P90) | DeepAR Opt. (MAE / P90 / IC90) | **GRU Ensamble (MAE / P90 / IC90)** |
|---|---|---:|---:|---:|---:|
| **Ventana** | `W1_Oct2025_Receso` | 58.49 / 16.00 | 67.25 / 18.59 | 56.46 / 13.82 / 86.53% | **48.39 / 11.82 / 89.21%** |
| **Ventana** | `W2_Nov2025_Puentes` | 62.69 / 16.63 | 64.67 / 15.75 | 58.27 / 13.22 / 86.77% | **51.74 / 12.13 / 88.32%** |
| **Ventana** | `W3_Mar2026_Reciente` | 60.05 / 16.76 | 96.30 / 26.30 | 66.22 / 18.11 / 89.29% | **55.57 / 15.32 / 89.13%** |
| **Horizonte** | Días 1–7 | 69.54 / 17.55 | 81.78 / 18.95 | 64.94 / **15.25** / 85.89% | **63.50** / 15.52 / 83.41% |
| **Horizonte** | Días 8–14 | 60.28 / 17.27 | 79.97 / 22.95 | 55.59 / 13.11 / 90.05% | **49.33 / 12.18 / 90.82%** |
| **Horizonte** | Días 15–30 | 56.43 / 15.55 | 67.45 / 18.30 | 58.99 / 15.14 / 86.75% | **47.04 / 11.92 / 90.41%** |

### Síntesis de Hallazgos Clave
1. **Ganador indiscutible (`GRU Global Encoder–Decoder`):** reduce el MAE en **-13.7%** frente a DeepAR Optimizado (`51.41` vs. `59.58`), **-14.9%** frente al GLM Específico (`60.38`), **-30.3%** frente al MLP (`73.71`) y **-26.4%** frente al Ingenuo (`69.81`), logrando `MASE = 0.8037` (**Tabla 5** y **Figura 10**).
2. **Desempeño sólido de `DeepAR Optimizado` como segundo lugar global:** con apenas `85,954` parámetros, DeepAR supera al GLM Específico en MAE (`59.58` vs. `60.38`), RMSE (`138.79` vs. `139.42`) y Pinball P90 (`14.69` vs. `16.42`, `-10.5%`), ganándole en **559 de 808 rutas (69.2%)** y superando al MLP en **683 de 808 rutas (84.5%)**.
3. **Evidencia empírica de *exposure bias* autorregresivo vs. predicción directa multi-horizonte (**Tabla 6** y **Figura 11**):** en corto plazo (`Días 1–7`), DeepAR (`MAE = 64.94`, `Pinball P90 = 15.25`) compite casi a la par con la GRU (`MAE = 63.50`, `P90 = 15.52`); sin embargo, al proyectar recursivamente hasta los `Días 15–30`, la acumulación de error autorregresivo degrada a DeepAR (`MAE = 58.99`, por debajo del GLM `56.43`), mientras la GRU Encoder–Decoder (predicción directa sin retroalimentación de errores) alcanza su mejor precisión (`MAE = 47.04`, `IC90 = 90.41%`).
4. **Dominancia a nivel de ruta y valor del calendario futuro:** la GRU vence a DeepAR en **542 de 808 rutas (67.1%)**, al GLM Específico en **675/808 (83.5%)** y al MLP en **725/808 (89.7%)**. En `W3_Mar2026_Reciente` (puente de San José y Semana Santa, **Figura 12**), el MLP sin calendario futuro colapsa a `MAE = 96.30`, DeepAR sube a `66.22`, y la GRU mantiene `MAE = 55.57` con `IC90 = 89.13%`.

![Figura 10. Diagramas de caja de 30 semillas (MLP vs. DeepAR vs. GRU vs. GLM)](../figures/gru/comparacion_boxplots_30_semillas.png)  
*Figura 10. Distribución del MAE y Pinball P90 a través de 30 semillas independientes para MLP, DeepAR Optimizado y GRU frente al GLM Específico. Fuente: elaboración propia.*

![Figura 11. Comparación de MAE por ventana de prueba y bloque de horizonte](../figures/gru/comparacion_ventana_horizonte_glm_mlp_gru.png)  
*Figura 11. Desempeño comparativo de GLM Específico, MLP Ensamble, DeepAR Optimizado y GRU Ensamble por ventana temporal (`W1`, `W2`, `W3`) y bloque de horizonte (`1–7`, `8–14`, `15–30`). Fuente: elaboración propia.*

![Figura 12. Ejemplos de pronóstico a 30 días en rutas principales](../figures/gru/comparacion_rutas_ejemplo_glm_mlp_gru.png)  
*Figura 12. Pronósticos a 30 días (`P50` e intervalo `IC90` de GRU) frente a DeepAR, GLM y MLP en corredores de alta demanda durante `W1` y `W3`. Fuente: elaboración propia.*

---

## 7. Cacería de la Alucinación (Hallazgos Documentados del Módulo 1)

Siguiendo el protocolo de verificación crítica de respuestas generadas por IA (6 campos obligatorios), se documentan **dos errores reales** detectados y corregidos durante la auditoría del Módulo 1:

### Hallazgo 1 — Cita normativa errónea sobre jornada de conductores (`configs/operacion.yaml`)
1. **Prompt literal:** *"Genera un archivo `configs/operacion.yaml` con los parámetros operativos estándar de transporte intermunicipal en Colombia (capacidades de bus, ocupación, tiempos de ciclo y normativa vigente de jornada laboral máxima de conductores para calcular cuántos conductores requiere cada vehículo)."*
2. **Respuesta relevante de la IA:** generó el bloque `conductores` fijando `jornada_max_horas_dia: 8.0` y anotando como respaldo legal literal: `# Resolución 1223 de 2014 (MinTransporte): límite máximo de 8 horas diarias de conducción para conductores de transporte intermunicipal de pasajeros`.
3. **Cómo sospechamos del error:** al revisar la trazabilidad legal para responder la Pregunta 2 del informe (normativa colombiana de jornada y descansos), resultó incoherente que una sola resolución ministerial de 2014 regulara simultáneamente la jornada laboral ordinaria (materia del Código Sustantivo del Trabajo, reformado por la Ley 2101 de 2021) y el transporte de pasajeros.
4. **Evidencia que lo refuta:** la lectura directa de los artículos 1 y 2 de la **Resolución 1223 de 2014** del Ministerio de Transporte confirma que su objeto y ámbito de aplicación se restringen exclusivamente al *«curso básico obligatorio de capacitación para los conductores de vehículos de carga que transportan mercancías peligrosas»*; no regula jornadas de conductores de pasajeros.
5. **Corrección aplicada:** se eliminó la referencia a la Resolución 1223 de 2014 en `configs/operacion.yaml` y en toda la documentación, sustituyéndola por las fuentes primarias vigentes: **CST Art. 161** modificado por la **Ley 2101 de 2021 (Arts. 2 y 3)** y la **Ley 2466 de 2025 (Art. 11)** (42 h/semana desde el 15 de julio de 2026; 8 h/día; descanso semanal CST Art. 172; vacaciones CST Art. 186), separando en un bloque propio la gestión de fatiga y límites operativos de conducción del **PESV (Resolución 40595 de 2022, MinTransporte)**.
6. **Lección aprendida:** los modelos de lenguaje frecuentemente mezclan números de resoluciones reales del mismo ministerio con ámbitos de aplicación distintos (*alucinación de atribución normativa*). Toda cita legal debe contrastarse contra el texto oficial vigente antes de incorporarse a un parámetro de negocio.

### Hallazgo 2 — Duplicación de festivo el `2025-06-30` y omisión en diccionario manual (`src/calendario.py` y `src/eda_utils.py`)
1. **Prompt literal:** *"Implementa en Python el calendario oficial de festivos de Colombia (2021–2027) según la Ley 51 de 1983 (Ley Emiliani) para generar `festivos.csv` y las banderas de calendario usadas en el EDA y en los modelos."*
2. **Respuesta relevante de la IA:** implementó `festivos_colombia_anio(anio)` en `src/calendario.py` concatenando cada festivo trasladable sin verificar colisiones de fecha, y paralelamente generó un diccionario manual `FESTIVOS_COLOMBIA[2025]` en `src/eda_utils.py` con 17 fechas.
3. **Cómo sospechamos del error:** durante la auditoría de integridad de llaves primarias sobre `data/processed/festivos.csv`, el conteo de filas (`126`) no coincidió con el conteo de fechas únicas (`125`), y al hacer `merge` por fecha en los cuadernos se detectó una duplicación inesperada el `2025-06-30`.
4. **Evidencia que lo refuta:** en 2025, la Pascua cayó el 20 de abril, por lo que el *Sagrado Corazón de Jesús* (Pascua + 68 días, trasladado al lunes siguiente por Ley 51 de 1983) cayó el **lunes 30 de junio de 2025**, exactamente el mismo lunes al que se trasladó *San Pedro y San Pablo* (29 de junio). `calendario.py` emitía dos filas para `2025-06-30`, mientras `eda_utils.py` omitía por completo *San Pedro y San Pablo*.
5. **Corrección aplicada:** en `src/calendario.py` se consolidaron los festivos por fecha única (`2025-06-30`: `Sagrado Corazón de Jesús / San Pedro y San Pablo`), verificando `0` duplicados (`125` filas únicas en `festivos.csv`), y se sincronizó `FESTIVOS_COLOMBIA[2025]` en `src/eda_utils.py`.
6. **Lección aprendida:** las reglas de calendario dependientes de la Pascua producen colisiones reales entre festivos móviles y festivos fijos trasladables; todo generador de tablas dimensionales debe incluir pruebas automáticas de unicidad de clave primaria.

---

## 8. Respuestas Cuantitativas a las 4 Preguntas de Negocio (`src/preguntas_negocio.py`)

Todos los cálculos siguientes consumen directamente `configs/operacion.yaml` y `src/flota.py` sobre la muestra triple pareada (`58,590` obs., `808` rutas) y se reproducen con `python -m modulo1_demanda.src.preguntas_negocio`.

### Pregunta 1 — Dimensionamiento de flota y sensibilidad (±10%)
* **Formulación operativa:**
  $$\text{Despachos}_{r,t} = \left\lceil \frac{\hat{D}_{r,t}}{C \cdot \rho} \right\rceil, \qquad \text{Vueltas/día}_r = \frac{H_{\text{op}}}{T_{\text{ciclo},r}}, \qquad \text{Vehículos}_{r,t} = \left\lceil \frac{\text{Despachos}_{r,t}}{\text{Vueltas/día}_r} \right\rceil$$
  donde $C = 40$ sillas (`BUS`), $\rho = 0.80$ (ocupación objetivo), $H_{\text{op}} = 16\text{ h/día}$ y $T_{\text{ciclo},r} = 2\left(\frac{d_r \cdot 1.35}{55} + 1\right)$ (sin piso artificial en `vueltas_dia`).
* **Resultado en `W1` (oct 2025, `760` rutas válidas, GRU `P90`, **Figura 13**):**
  * **Cota unidireccional (por sentido independiente):** promedio de **`4,860.5` buses/día** (pico de **`6,865` buses**), con costo operativo diario estimado de **`\$4,053.0 M COP/día`**.
  * **Operación coordinada por corredor bidireccional (`par_id`, `dimensionar_corredor()`):** al reutilizar la flota entre los sentidos `A→B` y `B→A` (`max(desp_ida, desp_regreso)` en los `238` pares con regreso), el requerimiento cae a **`3,766.1` buses/día** (pico de **`5,292` buses**), un ahorro estructural de **`-1,094.4` buses/día (-22.5%)**.
* **Sensibilidad ante ±10% (**Figura 14**):** variar la demanda en ±10% desplaza la flota en **`+8.74% / -8.82%`** (`±425` buses/día). El parámetro operativo más influyente es la **ventana de horas de operación** (`-10%` → **`+10.25%`** buses, `+498` buses/día), seguido de la **ocupación objetivo / capacidad en sillas** (`-10%` → **`+9.71%`** buses) y el **tiempo de ciclo** (`+10%` → **`+9.20%`** buses).

![Figura 13. Flota y conductores diarios requeridos en W1 (30 días)](../figures/gru/negocio_01_flota_conductores_30d.png)  
*Figura 13. Requerimiento diario de vehículos y conductores en la ventana `W1` (oct 2025) bajo pronósticos `GRU P50` y `GRU P90`. Fuente: elaboración propia.*

![Figura 14. Análisis de sensibilidad de la flota requerida ante variaciones de ±10%](../figures/gru/negocio_02_sensibilidad_flota.png)  
*Figura 14. Sensibilidad porcentual de la flota diaria ante cambios de ±10% en demanda, horas de operación, ocupación, capacidad y tiempo de ciclo. Fuente: elaboración propia.*

### Pregunta 2 — Dimensionamiento de conductores y normativa vigente
* **Formulación:**
  $$\text{Conductores}_{r,t} = \left\lceil \text{Vehículos}_{r,t} \cdot \frac{H_{\text{op}}}{J_{\max}} \cdot \frac{7}{D_{\text{sem}}} \cdot (1 + a) \right\rceil$$
  con $J_{\max} = 8\text{ h/día}$, $D_{\text{sem}} = 6\text{ días/semana}$ y $a = 8\%$ de reserva por vacaciones/incapacidades (**factor total: `2.52` conductores por bus**).
* **Normativa colombiana aplicable:** **CST Art. 161**, modificado por la **Ley 2101 de 2021** y la **Ley 2466 de 2025 (Art. 11)** (42 h/semana desde julio de 2026; 8 h/día ordinarias; descanso semanal CST Art. 172; vacaciones CST Art. 186), complementado por el **PESV (Resolución 40595 de 2022)** para gestión de fatiga y pausas activas.
* **Resultado (`W1`, GRU `P90`, **Figura 13**):** **`12,740.3` conductores/día** (pico `17,781`) bajo cota unidireccional, o **`9,918.0` conductores/día** (pico `13,864`) bajo coordinación por corredor bidireccional (`-22.2%`).

### Pregunta 3 — Valor económico del pronóstico (GRU Global vs. DeepAR Optimizado, GLM Específico e Ingenuo)

La **Tabla 7** y la **Figura 15** evalúan el costo total de desajuste sobre las **58,590 observaciones válidas de prueba** con los costos de `configs/operacion.yaml` (`\$45,000 COP` por pasajero sin atender y `\$480,000 COP` por vehículo-día ocioso).

**Tabla 7.** *Valor económico del pronóstico y selección óptima de cuantil sobre la muestra pareada exacta (`58,590` obs.).*  
*Fuente: elaboración propia (`results/preguntas_negocio/q3_valor_pronostico_gru_vs_glm.csv`).*

| Política de planeación | Pax sin atender | % Demanda no atendida | Vehículos-día sobrantes | Costo no atendidos (M COP) | Costo ociosos (M COP) | **Costo total desajuste (M COP)** |
|---|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional (Puntual) | 2,203,262 | 12.42% | 19,944 | \$99,146.8 | \$9,573.1 | **\$108,719.9** |
| GLM Específico — P50 | 1,650,202 | 9.30% | 24,395 | \$74,259.1 | \$11,709.6 | **\$85,968.7** |
| GLM Específico — P90 | 338,805 | 1.91% | 84,727 | \$15,246.2 | \$40,669.0 | **\$55,915.2** |
| GLM Específico — P95 | 180,651 | 1.02% | 119,034 | \$8,129.3 | \$57,136.3 | **\$65,265.6** |
| DeepAR Optimizado — P50 | 2,109,671 | 11.89% | 14,927 | \$94,935.2 | \$7,165.0 | **\$102,100.2** |
| DeepAR Optimizado — P75 | 968,413 | 5.46% | 34,836 | \$43,578.6 | \$16,721.3 | **\$60,299.9** |
| DeepAR Optimizado — P90 | 403,269 | 2.27% | 65,519 | \$18,147.1 | \$31,449.1 | **\$49,596.2** |
| DeepAR Optimizado — P95 | 229,482 | 1.29% | 88,681 | \$10,326.7 | \$42,566.9 | **\$52,893.6** |
| GRU Global — P50 | 1,370,773 | 7.73% | 19,106 | \$61,684.8 | \$9,170.9 | **\$70,855.7** |
| GRU Global — P75 | 569,668 | 3.21% | 41,014 | \$25,635.1 | \$19,686.7 | **\$45,321.8** |
| **GRU Global — P90 (Óptimo)** | **230,202** | **1.30%** | **71,690** | **\$10,359.1** | **\$34,411.2** | **\$44,770.3** |
| GRU Global — P95 | 126,663 | 0.71% | 95,878 | \$5,699.8 | \$46,021.4 | **\$51,721.3** |

* **Conclusión operativa:** **sí conviene dimensionar con el cuantil `P90`** debido a la fuerte asimetría de costos (`\$45k/pax` × 32 sillas = `\$1.44 M COP` de pérdida por bus faltante vs. `\$480k COP` por bus ocioso, relación 3:1). Aunque `DeepAR P90` ya mejora al GLM (`\$49,596.2 M COP`, ahorro de `\$6,319.0 M COP`, `-11.3%`), **`GRU Global P90` sigue siendo el óptimo económico absoluto (`\$44,770.3 M COP`)**, ahorrando **`\$4,825.9 M COP` (-9.7%)** frente a `DeepAR P90`, **`\$11,144.9 M COP` (-19.9%)** frente a `GLM P90` y **`\$63,949.6 M COP` (-58.8%)** frente al Ingenuo Estacional.

![Figura 15. Costo total de desajuste económico en millones de COP por política](../figures/gru/negocio_03_valor_pronostico_cop.png)  
*Figura 15. Descomposición del costo de desajuste (pasajeros no atendidos vs. flota ociosa) en millones de COP por modelo y cuantil operativo. Fuente: elaboración propia.*

### Pregunta 4 — Temporada alta vs. semana normal y estrategia de flota

La **Tabla 8** cuantifica la brecha entre días normales y días pico en las dos temporadas altas observadas en las ventanas de prueba.

**Tabla 8.** *Comparación de flota y conductores requeridos en temporada alta vs. operación normal (`GRU P90`).*  
*Fuente: elaboración propia (`results/preguntas_negocio/q4_temporada_alta_vs_normal.csv`).*

| Temporada alta evaluada | Buses/día normal | Buses/día pico | **Buses adicionales (prom. / pico máx.)** | **Conductores adicionales (prom. / pico máx.)** | Incremento |
|---|---:|---:|---:|---:|---:|
| **Semana de receso escolar (`W1`, oct 2025)** | 4,544.7 | 5,729.0 | **+1,184.3 / +2,320.3** | **+2,981.0 / +5,835.6** | **+26.1%** |
| **Puentes festivos (`W2`, nov 2025)** | 4,340.5 | 4,833.4 | **+492.9 / +1,009.5** | **+1,234.4 / +2,532.9** | **+11.4%** |

* **Recomendación estratégica:** cubrir la **demanda base permanente** (~4,340–4,545 buses unidireccionales; ~3,400–3,550 coordinados) con **flota propia**, y absorber el pico estacional (+11.4% a +26.1%, concentrado en ~8 días/mes) mediante **arrendamiento temporal / convenios interempresariales de despacho** y turnos flexibles concertados bajo la Ley 2466 de 2025, evitando inmovilizar capital en +1,184 a +2,320 vehículos ociosos el 73% del mes.

### Limitaciones del estudio
1. **Pasajeros en terminal vs. en vía:** la fuente SuperTransporte registra abordajes despachados desde terminal (`ORIGEN`), excluyendo pasajeros que abordan en carretera intermedia.
2. **Demanda censurada por oferta:** en días de saturación extrema, el registro histórico captura pasajeros efectivamente transportados (limitados por sillas disponibles), no demanda no atendida.
3. **Parámetros homogéneos de red:** los costos y tiempos de ciclo en `configs/operacion.yaml` representan promedios sectoriales; su calibración por empresa operadora refinará el costo exacto en COP.

---

## 9. Consideraciones Éticas y Uso Responsable de Datos

* **Privacidad y datos agregados:** el estudio utiliza exclusivamente registros administrativos abiertos y agregados por ruta y fecha (`datos.gov.co`), sin datos personales ni identificadores de pasajeros o conductores, cumpliendo con la **Ley 1581 de 2012** de protección de datos personales en Colombia.
* **Bienestar laboral y seguridad vial:** dimensionar conductores con margen normativo (CST Art. 161, Ley 2101 de 2021, Ley 2466 de 2025) y pausas de fatiga (PESV Res. 40595 de 2022) protege la seguridad de pasajeros y trabajadores frente a jornadas extenuantes en temporada alta.
* **Equidad territorial:** al entrenar un modelo global sobre las 853 rutas (incluyendo municipios intermedios y rurales), se evita que rutas de menor volumen queden desatendidas por falta de modelos locales, aunque se recomienda monitorear periódicamente el error relativo en rutas pequeñas donde la varianza porcentual es mayor.

---

## 10. Uso Transparente de Inteligencia Artificial

Durante el desarrollo del Módulo 1 se utilizaron asistentes de IA generativa como apoyo para: (i) estructuración inicial de scripts de limpieza, modelado en PyTorch y pruebas unitarias; (ii) diagnóstico de cuellos de botella de cómputo en CPU/GPU; y (iii) redacción y formateo técnico de reportes y visualizaciones interactivas.  
**Validación humana obligatoria:** todas las cifras métricas, resultados de entrenamiento (30 semillas en GPU), cálculos de flota/conductores y citas normativas fueron ejecutados, contrastados contra fuentes primarias oficiales y verificados mediante pruebas unitarias automatizadas (`23` pruebas en `modulo1_demanda/tests/`). Los errores detectados en generaciones asistidas por IA quedaron documentados íntegramente en la **Sección 7 (Cacería de la Alucinación)**.

---

## 11. Bibliografía (Norma APA 7.ª ed.)

* Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
* Congreso de la República de Colombia. (1983). *Ley 51 de 1983: Por la cual se traslada el descanso remunerado de algunos días festivos* (Ley Emiliani). Diario Oficial.
* Congreso de la República de Colombia. (2021). *Ley 2101 de 2021: Por medio de la cual se reduce la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se dictan otras disposiciones*. Diario Oficial.
* Congreso de la República de Colombia. (2025). *Ley 2466 de 2025: Por medio de la cual se modifica parcialmente normas laborales y se adopta una reforma laboral para el trabajo decente y digno en Colombia*. Diario Oficial.
* Departamento Administrativo Nacional de Estadística [DANE]. (2025). *DIVIPOLA — Códigos municipios* [Conjunto de datos `gdxc-w37w`]. Datos Abiertos Colombia. https://www.datos.gov.co/
* Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
* Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
* Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1711.05101
* McCullagh, P., & Nelder, J. A. (1989). *Generalized linear models* (2.ª ed.). Chapman & Hall/CRC.
* Ministerio de Educación Nacional de Colombia. (2007). *Decreto 1373 de 2007: Por el cual se establece una semana de receso estudiantil*. Diario Oficial.
* Ministerio de Transporte de Colombia. (2014). *Resolución 1223 de 2014: Por la cual se establecen los requisitos del curso básico obligatorio de capacitación para los conductores de vehículos de carga que transportan mercancías peligrosas*.
* Ministerio de Transporte de Colombia. (2022). *Resolución 40595 de 2022: Por la cual se adopta la metodología para el diseño, implementación y verificación de los Planes Estratégicos de Seguridad Vial (PESV)*.
* Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting*, 36(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001
* Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929–1958.
* Superintendencia de Transporte de Colombia. (2026). *Operación de pasajeros y despachos por carretera* [Conjunto de datos `eh75-8ah6`]. Datos Abiertos Colombia. https://www.datos.gov.co/
