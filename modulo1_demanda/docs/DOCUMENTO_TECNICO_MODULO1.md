# Documento Técnico Unificado — Módulo 1: Pronóstico de Demanda y Planeación de la Operación

**Proyecto:** Trabajo 3 — Redes Neuronales (Sistema Inteligente para Transporte Intermunicipal de Pasajeros en Colombia)  
**Última actualización:** 30 de noviembre de 2026  
**Dataset definitivo congelado:** `853` rutas activas (`238` pares bidireccionales exactos `A↔B`) · `1,294,001` registros diarios válidos  

---

## 1. Introducción al Problema

El transporte intermunicipal de pasajeros por carretera en Colombia moviliza millones de viajeros al año entre cientos de municipios con dinámicas altamente estacionales: picos abruptos en fines de semana, puentes festivos de la Ley Emiliani, semana de receso escolar de octubre y Semana Santa, combinados con valles pronunciados entre martes y miércoles.

Para una empresa operadora o un consorcio de terminales, **pronosticar la demanda diaria de pasajeros a 30 días por ruta** no es un ejercicio puramente estadístico, sino el insumo directo para tres decisiones operativas críticas:
1. **Dimensionamiento de flota:** cuántos despachos y cuántos buses se necesitan cada día en cada corredor según su tiempo de ciclo ida y regreso.
2. **Planeación de conductores bajo la ley colombiana:** cuántos conductores deben programarse respetando la jornada máxima laboral, descansos semanales, vacaciones y límites de fatiga.
3. **Gestión del riesgo asimétrico:** dejar pasajeros sin viajar en terminal cuesta aproximadamente **3 veces más** por bus faltante que tener un vehículo ocioso (`\$45,000 COP/pax` × 32 sillas = `\$1.44 M COP` frente a `\$480,000 COP/bus-día`).

Por esta asimetría de costos, un pronóstico meramente puntual (la media o mediana `P50`) resulta insuficiente. El objetivo técnico del Módulo 1 es construir, optimizar y comparar **modelos probabilísticos multi-horizonte a 30 días** que entreguen seis cuantiles ordenados (`P05, P10, P50, P75, P90, P95`), permitiendo planear la operación sobre el cuantil económicamente óptimo (`P90`) sin fuga de información temporal.

---

## 2. De los Datos Crudos al Dataset Final Congelado

### 2.1. Fuentes primarias oficiales
Todo el flujo es reproducible desde `modulo1_demanda/src/` a partir de tres fuentes públicas oficiales de Colombia y un archivo de parámetros operativos:
1. **Superintendencia de Transporte (`datos.gov.co`, dataset `eh75-8ah6`):** registros diarios de despachos y pasajeros por terminal, municipio origen/destino (DIVIPOLA), tipo de despacho (`ORIGEN` vs. `TRANSITO`) y clase de vehículo (`src/extract_data.py`).
2. **Catálogo Geográfico DIVIPOLA del DANE (`datos.gov.co`, dataset `gdxc-w37w`):** nombres oficiales y coordenadas WGS84 para calcular la distancia geodésica entre municipios y mapear la red nacional (`src/eda_utils.py`, **Figura 1**).
3. **Calendario colombiano determinista (`src/calendario.py`):** festivos oficiales 2021–2027 calculados algorítmicamente desde la **Ley 51 de 1983 (Ley Emiliani)** y la fecha de Pascua (`125` fechas únicas), más la semana de receso escolar de octubre (**Decreto 1373 de 2007**). Todas estas variables se conocen con $\ge 30$ días de anticipación (**cero fuga de información**).
4. **Parámetros operativos y normativa (`configs/operacion.yaml`):** capacidades nominales (`BUS = 40`, `BUSETA = 28`, `MICROBUS = 16`), costos en COP, jornada laboral (**CST Art. 161**, **Ley 2101 de 2021** y **Ley 2466 de 2025 Art. 11**) y gestión de fatiga (**PESV, Resolución 40595 de 2022**).

![Figura 1. Red nacional de rutas intermunicipales en Colombia](../figures/eda_02_mapa_red_nacional_colombia.png)  
*Figura 1. Cobertura geográfica de la red intermunicipal analizada con coordenadas DIVIPOLA (DANE) y flujos de SuperTransporte. Fuente: elaboración propia.*

### 2.2. Hallazgos del EDA y decisiones para congelar el dataset final
Al auditar los datos crudos (`notebooks/01` a `04b`) emergieron seis problemas estructurales que obligaron a definir reglas estrictas de limpieza antes de entrenar cualquier modelo (**Tabla 1**):

**Tabla 1.** *Decisiones técnicas que definen el conjunto de datos definitivo congelado (`src/build_dataset.py`).*  
*Fuente: elaboración propia a partir de `eh75-8ah6` (SuperTransporte) y `gdxc-w37w` (DANE).*

| Problema detectado en datos crudos | Regla aplicada en el dataset final | Impacto y justificación |
|---|---|---|
| **Doble conteo en terminales intermedias** | Variable objetivo estrictamente `pasajeros_origen` (despachos `ORIGEN`); `pasajeros_transito` queda solo como covariable histórica. | Evita contar dos veces un bus que pasa en tránsito por otra terminal. |
| **Hueco estructural de 2024 (~99% sin datos) y corte dic-2025** | Segmentación en 3 bloques continuos válidos: `B1` (`2021-01-01`–`2023-12-31`), `B2` (`2025-01-01`–`2025-11-29`) y `B3` (`2026-01-01`–`2026-03-30`). | Impide calcular rezagos o ventanas que crucen el vacío de 2024 (**Figura 2**). |
| **Fuga en selección de rutas** | Filtro estrictamente **pre-test**: $\ge 500$ días y media $\ge 25$ pax/día en `B1`, más $\ge 180$ días en `ene–sep 2025` (antes de abrir `W1`). | Elimina fuga del periodo de prueba. Universo final: **853 rutas** (`238` con par de regreso exacto). |
| **5 auto-bucles con distancia `0.0 km`** | Exclusión de filas donde `divipola_origen == divipola_destino` (Pitalito, Valledupar, Apartadó, Neiva, Montería). | Corrige distorsiones en tiempos de ciclo y conteo de corredores bidireccionales. |
| **5 anomalías DIVIPOLA por homonimia** | Excluidas `76001_47570`, `76001_08141`, `76001_70713`, `41298_08078`, `41298_08433` (rutas de 712–968 km en camioneta con 6–11 pax/despacho). | Evita que errores de codificación municipal contaminen el error global (**Figura 6**). |
| **Caídas de reporte confundidas con demanda cero** | `pasajeros_origen` conserva `NULL` cuando `dia_sin_registro_origen == 1`, y se etiqueta `dia_anomalo_cero_pax = 1` cuando `despachos_origen > 0` y `pasajeros_origen == 0`. | Evita penalizar a los modelos por fallas de transmisión (ej. Medellín 17–30 mar 2026 y Bogotá 12 mar 2026). |
| **Colisión de festivos el `2025-06-30`** | Consolidación por fecha única en `src/calendario.py` (`Sagrado Corazón / San Pedro y San Pablo`, `125` filas sin duplicados). | Garantiza unicidad de clave primaria en todos los cruces de calendario. |

Las **Figuras 2 a 6** resumen la evidencia exploratoria que guió el diseño de las arquitecturas neuronales:
* La **Figura 2** evidencia el hueco estructural de 2024 que justifica trabajar en tres bloques continuos independientes.
* La **Figura 3** confirma que fines de semana, festivos, vísperas, puentes y temporadas disparan la demanda, demostrando por qué las covariables futuras de calendario son indispensables.
* Las **Figuras 4 y 5** (descomposición STL y ACF/PACF hasta 42 días) muestran una fuerte periodicidad semanal (rezagos 7, 14, 21, 28), sustentando la elección de una **ventana histórica de 56 días** (8 semanas completas).
* La **Figura 6** muestra la concentración de Pareto del error en las rutas principales, motivando la auditoría de anomalías y los modelos globales compartidos.

![Figura 2. Cobertura mensual de registros y hueco estructural de 2024](../figures/eda_01_cobertura_mensual.png)  
*Figura 2. Cobertura mensual de despachos `ORIGEN` (2021–2026) y delimitación de los bloques `B1`, `B2` y `B3`. Fuente: elaboración propia.*

![Figura 3. Validación empírica de hipótesis de calendario](../figures/eda_07_hipotesis_demanda.png)  
*Figura 3. Efecto de fines de semana, festivos, puentes y temporadas altas sobre la demanda diaria. Fuente: elaboración propia.*

![Figura 4. Descomposición STL de la serie Bogotá–Cali](../figures/eda_08_descomposicion_stl_bog_cali.png)  
*Figura 4. Descomposición estacional-tendencia (STL) de la ruta representativa Bogotá–Cali. Fuente: elaboración propia.*

![Figura 5. Funciones de autocorrelación ACF y PACF](../figures/eda_09_acf_pacf.png)  
*Figura 5. Autocorrelación (ACF) y autocorrelación parcial (PACF) hasta 42 días con armónicos dominantes cada 7 días. Fuente: elaboración propia.*

![Figura 6. Concentración de Pareto del error acumulado por ruta](../figures/diag_01_top20_error_acumulado.png)  
*Figura 6. Top 20 rutas por contribución al error absoluto acumulado. Fuente: elaboración propia.*

### 2.3. Protocolo de evaluación temporal (sin fuga)
Todos los modelos se entrenaron, validaron y probaron exactamente sobre las mismas fronteras temporales y evaluando únicamente días con reporte válido (`dia_sin_registro_origen == 0` y `dia_anomalo_cero_pax == 0`):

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

---

## 3. Modelos Utilizados: Teoría, Arquitecturas y Desempeño Individual

### 3.0. Fundamentación matemática común de las redes neuronales
Las tres arquitecturas de aprendizaje profundo implementadas (`MLP Global`, `DeepAR Optimizado` y `GRU Global`) comparten los siguientes pilares:
* **Neurona artificial y transformación afín:** $\mathbf{h} = \phi(\mathbf{W}\mathbf{x} + \mathbf{b})$, donde $\phi$ introduce no linealidad mediante **ReLU** ($\max(0, z)$ en el MLP), **sigmoide** ($\sigma(z) = (1+e^{-z})^{-1}$ en compuertas recurrentes), **tangente hiperbólica** ($\tanh(z)$ en estados candidatos) y **softplus** ($\log(1+e^z) > 0$ para garantizar positividad en parámetros Binomiales Negativos e incrementos estrictamente monótonos entre cuantiles).
* **Entrenamiento por *Backpropagation* y AdamW:** los gradientes $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ se propagan hacia atrás (y a través del tiempo en DeepAR/GRU) y se actualizan con **AdamW** (Loshchilov & Hutter, 2019), desacoplando la regularización $L_2$ ($\lambda$) de los momentos adaptativos:
  $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^{\odot 2}, \quad \boldsymbol{\theta}_t = (1 - \eta\lambda)\boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
* **Regularización y estabilidad:** *Dropout* (Srivastava et al., 2014), recorte de norma de gradiente (*gradient clipping*), `ReduceLROnPlateau`, parada temprana (*early stopping*) en validación (`ago–sep 2025`) y entrenamiento de **30 semillas independientes (`42..71`)** para cuantificar varianza y construir ensambles por promedio de cuantiles.
* **Pérdida cuantílica (*Pinball Loss*, Koenker & Bassett, 1978):** utilizada como pérdida directa en MLP/GRU y como métrica probabilística universal en todos los modelos:
  $$\mathcal{L}_{\text{pinball}}(y, \hat{q}_\tau) = \max\big(\tau(y - \hat{q}_\tau),\; (\tau - 1)(y - \hat{q}_\tau)\big)$$

---

### 3.1. Línea Base — Ingenuo Estacional (`src/modelos_referencia.py`)
* **Teoría:** para cada horizonte $h \in \{1,\dots,30\}$, proyecta el último valor observado del mismo día de la semana disponible en el origen $t$: $\hat{y}_{r,t+h} = y_{r,\, t+h - 7\lceil h/7 \rceil}$. Define el denominador del **MASE** (Hyndman & Koehler, 2006) sobre entrenamiento ($\text{MAE}_{\text{naive, train}} = 63.9633$ pax).
* **Desempeño (prueba completa `73,495` obs.):** `MAE = 65.98`, `RMSE = 167.88`, `MASE = 1.0315`. (En muestra pareada `58,590` obs.: `MAE = 69.81`, `MASE = 1.0914`).

---

### 3.2. Modelo de Referencia — GLM Poisson Global y Específico por Ruta (`src/modelos_referencia.py`)
* **Teoría:** modela el conteo diario no negativo ($y \ge 0$) con enlace logarítmico y regularización $L_2$ (McCullagh & Nelder, 1989):
  $$\log \mathbb{E}[y_{r,t+h} \mid \mathbf{x}_{r,t+h}] = \beta_0 + \mathbf{w}^\top \mathbf{x}_{r,t+h}, \qquad \min_{\beta_0,\mathbf{w}} \frac{1}{N}\sum_{i=1}^N \left(\hat{\mu}_i - y_i \log \hat{\mu}_i\right) + \frac{\alpha}{2}\|\mathbf{w}\|_2^2$$
  Usa predictores estrictamente causales (rezagos $\ge 30$ días, medias/desviaciones móviles rezagadas 30 días, armónicos `sin/cos` y calendario). Los intervalos probabilísticos (`P05`–`P95`) se obtienen por calibración empírica de residuos estandarizados en escala `log1p` sobre validación.
* **Desempeño (prueba completa `73,495` obs., **Figuras 7 y 8**):**
  * **GLM Poisson Global** (1 modelo único, ~900 params): `MAE = 62.00`, `RMSE = 153.59`, `MASE = 0.9693`.
  * **GLM Poisson Específico** (853 modelos independientes, ~32,400 params, 100% convergido): `MAE = 56.87`, `RMSE = 139.12`, `MASE = 0.8891`, `Pinball P90 = 15.96`, `IC90 = 87.66%`. Es una referencia estadística muy exigente, pero no comparte información dinámica no lineal entre rutas.

![Figura 7. Error por horizonte de los modelos de referencia (Ingenuo y GLM)](../figures/ref_01_error_por_horizonte.png)  
*Figura 7. Evolución del error diario a lo largo del horizonte de 30 días para los modelos de referencia. Fuente: elaboración propia.*

![Figura 8. Diagnóstico de residuos del GLM Poisson Específico](../figures/ref_02_diagnostico_residuos.png)  
*Figura 8. Distribución y calibración de residuos del GLM Poisson Específico utilizados para construir los intervalos probabilísticos. Fuente: elaboración propia.*

---

### 3.3. Red Neuronal 1 — MLP Global con Ventanas de Rezagos y Cuantiles (`src/mlp/model.py`)
* **Teoría y arquitectura (**Figura 9**):** red densa *feedforward* global (`324,996` parámetros) que aplana una ventana histórica de `56 días × 4 canales` (`224` entradas), la concatena con `log1p(dist_km)` y un *embedding* de ruta (`853 → 16`), atraviesa tres bloques `Linear(512 → 256 → 128) + ReLU + Dropout(0.20)` y proyecta directamente los `6 × 30` cuantiles con monotonía garantizada por construcción ($q_k = q_{k-1} + \text{softplus}(\Delta_k)$). Se entrena minimizando *Pinball Loss* sobre `log1p` estandarizado (*train-only*).
* **Desempeño (30 semillas reentrenadas sobre las 853 rutas limpias, **Figura 10**):**
  * **30 semillas individuales:** `MAE = 76.13 ± 1.85` `[72.08 – 80.31]`, `Pinball P90 = 20.81 ± 0.63`, `IC90 = 89.16 ± 0.74%`.
  * **Ensamble 30 semillas (muestra pareada `58,590` obs.):** `MAE = 73.71`, `RMSE = 174.44`, `MASE = 1.1523`, `Pinball P90 = 19.54`, `IC90 = 90.51%` (anchura `324.8`).
  * **Diagnóstico:** logra cobertura excelente, pero **no recibe covariables futuras de calendario**, por lo que colapsa en ventanas con festivos móviles o Semana Santa (`W3_Mar2026`: `MAE = 96.30`).

![Figura 9. Arquitectura detallada del MLP Global con ventanas de rezagos](../figures/mlp/arquitectura_detallada.png)  
*Figura 9. Arquitectura de la red neuronal densa `MLPGlobal` (`324,996` parámetros) con *embedding* de ruta y salida cuantílica monótona. Fuente: elaboración propia.*

![Figura 10. Curvas de entrenamiento y parada temprana del MLP Global (30 semillas)](../figures/mlp/curvas_entrenamiento_30_semillas_con_parada.png)  
*Figura 10. Convergencia de la pérdida *Pinball* y épocas de parada temprana en las 30 semillas del MLP Global. Fuente: elaboración propia.*

---

### 3.4. Red Neuronal 2 — DeepAR Probabilístico Autorregresivo (`src/deepar/model.py`)
* **Teoría y arquitectura (**Figura 11**):** implementación de **DeepAR** (Salinas et al., 2020) con verosimilitud **Binomial Negativa** para conteos sobredispersos:
  $$p(y_{r,t} \mid \mu_{r,t}, \alpha_{r,t}) = \frac{\Gamma\left(y_{r,t} + \alpha_{r,t}^{-1}\right)}{\Gamma(y_{r,t}+1)\,\Gamma(\alpha_{r,t}^{-1})} \left(\frac{1}{1+\alpha_{r,t}\mu_{r,t}}\right)^{\alpha_{r,t}^{-1}} \left(\frac{\alpha_{r,t}\mu_{r,t}}{1+\alpha_{r,t}\mu_{r,t}}\right)^{y_{r,t}}$$
  A diferencia del MLP, incorpora las **12 covariables futuras de calendario** paso a paso junto al *embedding* de ruta y la demanda previa. En entrenamiento aplica *teacher forcing* minimizando la log-verosimilitud negativa (NLL); en inferencia a 30 días realiza **muestreo Monte Carlo autorregresivo** ($S = 200$ trayectorias/semilla) retroalimentando cada muestra $\tilde{y}_{t+h}$ al paso siguiente.
* **Optimización bayesiana (`Optuna TPE`, 12 ensayos en GPU CUDA):** el ensayo ganador (`#11`, `configs/deepar_optimizado.yaml`) eligió **1 capa recurrente**, `hidden_size = 64`, `embedding_dim = 32`, `dropout = 0.052`, `lr = 9.94e-4`, `batch_size = 256` (**`85,954` parámetros**, el modelo neuronal más compacto).
* **Desempeño (30 semillas sobre 853 rutas, **Figura 12**):**
  * **30 semillas individuales:** `MAE = 61.36 ± 1.95` `[57.46 – 66.39]`, `Pinball P90 = 15.78 ± 0.95`, `IC90 = 86.26 ± 1.02%`.
  * **Ensamble 30 semillas (muestra pareada `58,590` obs.):** `MAE = 59.58`, `RMSE = 138.79`, `MASE = 0.9315`, `Pinball P90 = 14.69`, `IC80 = 78.45%` (`160.5`), `IC90 = 87.32%` (`206.4`). **Supera al GLM Específico en 559/808 rutas (69.2%)** y ocupa un sólido **2.º lugar global**, pero sufre acumulación de error autorregresivo (*exposure bias*) en los días 15–30.

![Figura 11. Arquitectura DeepAR Probabilístico Autorregresivo (Optuna Ensayo #11)](../figures/deepar_optimizado/arquitectura_deepar.png)  
*Figura 11. Diagrama arquitectónico de `DeepAR` optimizado (`85,954` parámetros) con cabeza Binomial Negativa y retroalimentación Monte Carlo autorregresiva. Fuente: elaboración propia.*

![Figura 12. Curvas de entrenamiento y validación de DeepAR Optimizado (30 semillas)](../figures/deepar_optimizado/curvas_entrenamiento.png)  
*Figura 12. Evolución de la pérdida NLL Binomial Negativa en entrenamiento y validación para las 30 semillas de DeepAR Optimizado. Fuente: elaboración propia.*

---

### 3.5. Red Neuronal 3 — GRU Global Encoder–Decoder con Covariables Futuras (`src/gru/model.py`)
* **Teoría y arquitectura (**Figura 13**):** diseñada para combinar lo mejor de ambos mundos —**predicción directa multi-horizonte sin *exposure bias*** (como el MLP) e **inyección secuencial de calendario futuro** (como DeepAR)— usando celdas **GRU** (Cho et al., 2014):
  $$z_t = \sigma(W_z x_t + U_z h_{t-1}), \quad r_t = \sigma(W_r x_t + U_r h_{t-1}), \quad \tilde{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1})), \quad h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$
  El **Encoder GRU** comprime los 56 días históricos (`[B, 56, 5]` concatenados con el contexto de ruta `Embedding(16) + log1p(dist_km)`) en el estado oculto $h_T$. El **Decoder GRU** parte de $h_0 = h_T$, recorre los 30 días futuros recibiendo en cada paso las **12 covariables deterministas de calendario futuro** + contexto de ruta, y proyecta mediante `LayerNorm + Dropout + Linear(128 → 6) + softplus/cumsum` los 6 cuantiles monótonos directamente bajo *Pinball Loss*.
* **Búsqueda de hiperparámetros (8 configuraciones en GPU CUDA, **Tabla 2** y **Figura 14**):** la configuración ganadora (`gru_h128_l1_d15_lr1e3`, **1 capa**, `hidden = 128`, `dropout = 0.15`, `lr = 1e-3`, **`134,038` parámetros**) superó en validación (`Val Pinball = 0.05234`, `Val MAE = 49.90`) a modelos hasta **9.4× más grandes** (`1.26M` parámetros).
* **Desempeño (30 semillas sobre 853 rutas, **Figura 15**):**
  * **30 semillas individuales:** `MAE = 54.41 ± 0.65` `[52.87 – 55.92]`, `Pinball P90 = 13.76 ± 0.27`, `IC90 = 87.36 ± 0.68%` (3× más estable que MLP y DeepAR; incluso su peor semilla individual supera al GLM y a la mejor semilla de DeepAR).
  * **Ensamble 30 semillas (muestra pareada `58,590` obs.):** **`MAE = 51.41`**, **`RMSE = 121.20`**, **`MASE = 0.8037`**, **`Pinball P90 = 12.82`**, **`IC80 = 80.60%` (`158.1`)**, **`IC90 = 88.87%` (`216.3`)**.

**Tabla 2.** *Búsqueda sistemática de hiperparámetros de `GRUGlobalCuantiles` en GPU CUDA sobre validación (`ago–sep 2025`, semilla 42).*  
*Fuente: elaboración propia (`results/gru/busqueda_hiperparametros.csv`).*

| Configuración | `hidden` | Capas | Dropout | LR | # Parámetros | Val Pinball (std) | Val MAE | Val IC90 | Tiempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gru_h128_l1_d15_lr1e3` (Ganadora)** | **128** | **1** | **0.15** | **0.0010** | **134,038** | **0.05234** | **49.90** | **88.58%** | **148.2** |
| `gru_h256_l2_d30_lr5e4` | 256 | 2 | 0.30 | 0.0005 | 1,259,678 | 0.05256 | 49.92 | 87.46% | 457.6 |
| `gru_h192_l2_d25_lr1e3` | 192 | 2 | 0.25 | 0.0010 | 728,670 | 0.05258 | 51.18 | 87.45% | 721.2 |
| `gru_h128_l2_d20_lr1e3` | 128 | 2 | 0.20 | 0.0010 | 332,182 | 0.05262 | 50.37 | 88.08% | 185.6 |
| `gru_h64_l1_d10_lr1e3` | 64 | 1 | 0.10 | 0.0010 | 49,238 | 0.05303 | 51.05 | 89.71% | 131.3 |

![Figura 13. Arquitectura ganadora GRU Global Encoder–Decoder](../figures/gru/arquitectura_gru.png)  
*Figura 13. Diagrama arquitectónico de `GRUGlobalCuantiles` (`gru_h128_l1_d15_lr1e3`, `134,038` parámetros) con inyección paso a paso de calendario futuro en el Decoder. Fuente: elaboración propia.*

![Figura 14. Búsqueda de hiperparámetros de la GRU Global](../figures/gru/busqueda_hiperparametros_gru.png)  
*Figura 14. Compromiso entre pérdida en validación, tamaño paramétrico y tiempo de entrenamiento en las 8 arquitecturas GRU evaluadas. Fuente: elaboración propia.*

![Figura 15. Curvas de entrenamiento y validación de la GRU Global (30 semillas)](../figures/gru/curvas_entrenamiento_gru.png)  
*Figura 15. Convergencia estable de la pérdida *Pinball* en entrenamiento y validación a lo largo de las 30 semillas de la GRU Global. Fuente: elaboración propia.*

---

## 4. Comparación Final Integrada: Cuál Fue el Mejor Modelo y Por Qué

Todas las métricas de las **Tablas 3 y 4** se calcularon sobre la **intersección pareada exacta 1:1** de todos los modelos (**58,590 observaciones válidas**, **808 rutas**, valores reales idénticos y denominador `MASE = 63.9633` pax).

**Tabla 3.** *Comparación final integrada de todos los modelos del Módulo 1 (`58,590` obs., `808` rutas).*  
*Fuente: elaboración propia (`results/gru/comparacion_final_4modelos_modulo1.csv`).*

| Modelo | Tipo | # Params | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80% (Anchura) | IC 90% (Anchura) | Costo Q3 `P90` (M COP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenuo Estacional | Base | 0 | 69.81 | 166.70 | 1.0914 | — | — | — | — | \$108,719.9 |
| GLM Poisson Global | Referencia | ~900 | 65.57 | 153.17 | 1.0252 | — | — | — | — | — |
| GLM Poisson Específico (por ruta) | Referencia | ~32,400 | 60.38 | 139.42 | 0.9440 | 30.19 | 16.42 | 77.40% (182.2) | 88.14% (257.0) | \$55,915.2 |
| MLP Global Ensamble (30 sem.) | DL Denso | 324,996 | 73.71 | 174.44 | 1.1523 | 36.85 | 19.54 | 82.80% (214.3) | 90.51% (324.8) | — |
| DeepAR Optimizado Ensamble (30 sem.) | DL Autorregresivo | 85,954 | 59.58 | 138.79 | 0.9315 | 29.79 | 14.69 | 78.45% (160.5) | 87.32% (206.4) | \$49,596.2 |
| **GRU Global Ensamble (30 sem.)** | **DL Secuencial** | **134,038** | **51.41** | **121.20** | **0.8037** | **25.70** | **12.82** | **80.60% (158.1)** | **88.87% (216.3)** | **\$44,770.3** |

**Tabla 4.** *Desglose por ventana de prueba y bloque de horizonte (`58,590` obs. pareadas).*  
*Fuente: elaboración propia.*

| Dimensión | Segmento | GLM Específico (MAE / P90) | MLP Ensamble (MAE / P90) | DeepAR Opt. (MAE / P90 / IC90) | **GRU Ensamble (MAE / P90 / IC90)** |
|---|---|---:|---:|---:|---:|
| **Ventana** | `W1_Oct2025_Receso` | 58.49 / 16.00 | 67.25 / 18.59 | 56.46 / 13.82 / 86.53% | **48.39 / 11.82 / 89.21%** |
| **Ventana** | `W2_Nov2025_Puentes` | 62.69 / 16.63 | 64.67 / 15.75 | 58.27 / 13.22 / 86.77% | **51.74 / 12.13 / 88.32%** |
| **Ventana** | `W3_Mar2026_Reciente` | 60.05 / 16.76 | 96.30 / 26.30 | 66.22 / 18.11 / 89.29% | **55.57 / 15.32 / 89.13%** |
| **Horizonte** | Días 1–7 | 69.54 / 17.55 | 81.78 / 18.95 | 64.94 / **15.25** / 85.89% | **63.50** / 15.52 / 83.41% |
| **Horizonte** | Días 8–14 | 60.28 / 17.27 | 79.97 / 22.95 | 55.59 / 13.11 / 90.05% | **49.33 / 12.18 / 90.82%** |
| **Horizonte** | Días 15–30 | 56.43 / 15.55 | 67.45 / 18.30 | 58.99 / 15.14 / 86.75% | **47.04 / 11.92 / 90.41%** |

### ¿Cuál fue el mejor modelo y por qué?
El **mejor modelo del Módulo 1** es indiscutiblemente el **`GRU Global Encoder–Decoder (Ensamble 30 semillas)`** (`MAE = 51.41`, `MASE = 0.8037`, `Pinball P90 = 12.82`), por **cuatro razones técnicas demostradas empíricamente** (**Figuras 16, 17 y 18**):

1. **Inyección de covariables futuras de calendario (ventaja decisiva sobre el MLP):** el MLP (`MAE = 73.71`) carece de calendario futuro y colapsa en `W3_Mar2026_Reciente` (`MAE = 96.30`, puente de San José + Semana Santa). Al inyectar las 12 covariables deterministas en cada paso del *Decoder*, la GRU reduce el error un **-30.3% global** y gana en **725/808 rutas (89.7%)**.
2. **Predicción directa multi-horizonte sin *exposure bias* (ventaja decisiva sobre DeepAR):** DeepAR Optimizado (`MAE = 59.58`) es un excelente 2.º lugar que supera al GLM en **69.2% de las rutas** y compite a la par con la GRU en los `Días 1–7` (`64.94` vs. `63.50`); sin embargo, al muestrear recursivamente hasta los `Días 15–30`, la retroalimentación de sus propios errores lo degrada (`58.99`), mientras la GRU Encoder–Decoder (predicción directa sin retroalimentación) logra allí su mejor precisión (`47.04`), superando a DeepAR en **-13.7% de MAE**, **-12.7% de Pinball P90** y **542/808 rutas (67.1%)**.
3. **Aprendizaje global no lineal + parsimonia (ventaja sobre el GLM Específico):** frente a 853 modelos lineales aislados (`MAE = 60.38`), la GRU comparte patrones estacionales entre todas las rutas con solo **1 capa y `134,038` parámetros**, reduciendo el MAE en **-14.9%**, el Pinball P90 en **-21.9%** y venciendo en **675/808 rutas (83.5%)**, con bandas `IC90` más estrechas (`216.3` vs. `257.0`) y mejor calibradas (`88.87%` vs. `88.14%`).
4. **Máxima estabilidad y valor económico:** su varianza entre 30 semillas es **3× menor** (`±0.65` vs. `±1.85` del MLP y `±1.95` de DeepAR), y al traducirse a operación diaria (**Figura 19**), `GRU P90` alcanza el menor costo total de desajuste (**`\$44,770.3 M COP`**), ahorrando **`\$4,825.9 M COP` (-9.7%)** frente a `DeepAR P90`, **`\$11,144.9 M COP` (-19.9%)** frente a `GLM P90` y **`\$63,949.6 M COP` (-58.8%)** frente al Ingenuo Estacional.

![Figura 16. Distribución de MAE y Pinball P90 en 30 semillas (MLP vs. DeepAR vs. GRU vs. GLM)](../figures/gru/comparacion_boxplots_30_semillas.png)  
*Figura 16. Comparación de estabilidad entre 30 semillas para los tres modelos neuronales frente a la línea de referencia del GLM Específico. Fuente: elaboración propia.*

![Figura 17. Comparación de MAE por ventana de prueba y bloque de horizonte](../figures/gru/comparacion_ventana_horizonte_glm_mlp_gru.png)  
*Figura 17. Desempeño pareado de GLM, MLP, DeepAR Optimizado y GRU Global por ventana temporal y bloque de horizonte (evidenciando el *exposure bias* de DeepAR en días 15–30). Fuente: elaboración propia.*

![Figura 18. Trayectorias de pronóstico a 30 días en rutas principales](../figures/gru/comparacion_rutas_ejemplo_glm_mlp_gru.png)  
*Figura 18. Series reales frente a pronósticos a 30 días de GRU (`P50` e `IC90`), DeepAR, GLM y MLP en corredores principales durante `W1` y `W3`. Fuente: elaboración propia.*

---

## 5. Traducción a Operación: Flota, Conductores y Valor Económico

Aplicando `configs/operacion.yaml` y `src/flota.py` sobre el modelo ganador (`GRU Global — P90`, **Figuras 19, 20 y 21**):
* **Flota y conductores (`W1`, oct 2025, `760` rutas válidas):** `4,860.5` buses/día (`12,740.3` conductores/día, factor `2.52` cond/bus bajo CST Art. 161 / Ley 2101 de 2021 / Ley 2466 de 2025 Art. 11 y PESV Res. 40595 de 2022) bajo cota unidireccional, o **`3,766.1` buses/día (`9,918.0` conductores/día, ahorro del `-22.5%`)** al coordinar los `238` corredores bidireccionales (`par_id`).
* **Sensibilidad ±10%:** el parámetro más crítico es la ventana de horas de operación (`-10%` → `+10.25%` buses), seguido de ocupación/capacidad (`+9.71%`), tiempo de ciclo (`+9.20%`) y demanda (`+8.74%`).
* **Temporada alta vs. normal:** la semana de receso escolar incrementa la flota en **`+26.1%`** (`+1,184` buses promedio / `+2,320` en pico) y los puentes de noviembre en **`+11.4%`** (`+493` promedio / `+1,010` en pico), recomendando flota propia para la demanda base y arrendamiento/convenios temporales para picos.

![Figura 19. Valor económico del pronóstico en millones de COP](../figures/gru/negocio_03_valor_pronostico_cop.png)  
*Figura 19. Costo total de desajuste (pasajeros sin atender vs. buses ociosos) por modelo y cuantil operativo sobre las `58,590` observaciones de prueba. Fuente: elaboración propia.*

![Figura 20. Flota y conductores diarios requeridos en W1 (30 días)](../figures/gru/negocio_01_flota_conductores_30d.png)  
*Figura 20. Programación diaria de vehículos y conductores en `W1` bajo `GRU P50` y `GRU P90`. Fuente: elaboración propia.*

![Figura 21. Análisis de sensibilidad de la flota requerida (±10%)](../figures/gru/negocio_02_sensibilidad_flota.png)  
*Figura 21. Variación porcentual de la flota diaria ante cambios de ±10% en demanda y parámetros operativos. Fuente: elaboración propia.*

---

## 6. Cacería de la Alucinación, Ética, Uso de IA y Bibliografía

### 6.1. Cacería de la Alucinación (2 hallazgos reales documentados)
1. **Cita normativa errónea (`configs/operacion.yaml`):** una generación asistida por IA citó la *Resolución 1223 de 2014* como respaldo de la jornada de 8 h para conductores de pasajeros. Al verificar los artículos 1–2 de la fuente primaria se comprobó que esa resolución regula exclusivamente *mercancías peligrosas*. Se corrigió citando **CST Art. 161 / Ley 2101 de 2021 / Ley 2466 de 2025 Art. 11** y separando fatiga al **PESV (Resolución 40595 de 2022)**.
2. **Festivo duplicado el `2025-06-30` (`src/calendario.py` y `src/eda_utils.py`):** al coincidir *Sagrado Corazón* y *San Pedro y San Pablo* el mismo lunes por Ley Emiliani, `calendario.py` emitía dos filas duplicadas (`126` en lugar de `125` fechas únicas) mientras `eda_utils.py` omitía uno. Se consolidó por fecha única con prueba de unicidad.

### 6.2. Ética y Uso Transparente de IA
* **Datos y ética:** uso exclusivo de datos administrativos agregados sin información personal (**Ley 1581 de 2012**), protegiendo la seguridad vial con márgenes normativos de descanso y cubriendo rutas intermedias/rurales mediante aprendizaje global.
* **Uso de IA:** empleada como apoyo en estructuración de código, diagnóstico de rendimiento y redacción; todas las cifras, entrenamientos (30 semillas), citas normativas y `28` pruebas unitarias (`23 OK`, `5` opcionales de Optuna) fueron verificados empíricamente.

### 6.3. Bibliografía (APA 7.ª ed.)
* Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
* Congreso de la República de Colombia. (1983). *Ley 51 de 1983* (Ley Emiliani). Diario Oficial.
* Congreso de la República de Colombia. (2021). *Ley 2101 de 2021*. Diario Oficial.
* Congreso de la República de Colombia. (2025). *Ley 2466 de 2025*. Diario Oficial.
* DANE. (2025). *DIVIPOLA — Códigos municipios* [`gdxc-w37w`]. Datos Abiertos Colombia. https://www.datos.gov.co/
* Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
* Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
* Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*. https://arxiv.org/abs/1711.05101
* McCullagh, P., & Nelder, J. A. (1989). *Generalized linear models* (2.ª ed.). Chapman & Hall/CRC.
* Ministerio de Educación Nacional de Colombia. (2007). *Decreto 1373 de 2007*. Diario Oficial.
* Ministerio de Transporte de Colombia. (2014). *Resolución 1223 de 2014*.
* Ministerio de Transporte de Colombia. (2022). *Resolución 40595 de 2022 (PESV)*.
* Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting*, 36(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001
* Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(56), 1929–1958.
* Superintendencia de Transporte de Colombia. (2026). *Operación de pasajeros y despachos por carretera* [`eh75-8ah6`]. Datos Abiertos Colombia. https://www.datos.gov.co/
