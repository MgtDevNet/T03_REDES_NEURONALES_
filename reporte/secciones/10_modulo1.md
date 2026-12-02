# Módulo 1: pronóstico de demanda y planeación de la operación

## Caso de uso y descripción del conjunto original

El pronóstico de demanda está dirigido a los **equipos de planeación operativa y gerencia de flota** de empresas de transporte intermunicipal de pasajeros por carretera en Colombia (así como a administradores de terminales). Su propósito es respaldar decisiones tácticas de **programación de despachos diarios, dimensionamiento de flota propia frente a arrendamiento en picos, asignación de cuadros de turnos de conductores y presupuestación de costos** con una anticipación de **30 días calendario**. Este horizonte permite negociar convenios de flota adicional antes de puentes y temporadas escolares, publicar turnos cumpliendo la jornada laboral vigente y anticipar caídas o repuntes de ocupación. En cada origen de pronóstico, el sistema utiliza únicamente información estrictamente disponible hasta el día anterior: el historial diario de abordajes (`ORIGEN` y `TRANSITO`) de los últimos 56 días, la distancia geodésica entre municipios y el calendario determinista de festivos, puentes y temporadas.

El archivo original descargado del portal de datos abiertos (`data/raw/operacion_pasajeros.parquet`) contiene **49,202,812 registros** y **10 variables** por despacho horario en terminales habilitadas; la @tbl-m1-diccionario resume su significado según el diccionario oficial [@supertransporte2026].

Tabla: Diccionario de variables del conjunto original de operación de pasajeros (49,202,812 registros) {#tbl-m1-diccionario}

| Variable | Tipo | Significado operativo |
|---|---|---|
| `terminal` | Texto | Terminal de transporte terrestre donde se registra el despacho. |
| `clase_vehiculo` | Texto | Tipología del vehículo despachado (`BUS`, `BUSETA`, `MICROBUS`, camioneta, etc.). |
| `nivel_servicio` | Texto | Categoría comercial del servicio (básico, preferencial, lujo, etc.). |
| `municipio_origen_ruta` | Texto | Código DIVIPOLA y nombre del municipio de origen de la ruta. |
| `municipio_destino_ruta` | Texto | Código DIVIPOLA y nombre del municipio de destino de la ruta. |
| `fecha_despacho` | Fecha | Día calendario del despacho (`YYYY-MM-DD`). |
| `hora_despacho` | Texto | Hora registrada de salida del vehículo desde la terminal. |
| `tipo_despacho` | Texto | Clasificación del despacho: `ORIGEN` (inicio de ruta en terminal) o `TRANSITO` (paso intermedio). |
| `despachos` | Entero | Número de vehículos despachados en el registro. |
| `pasajeros` | Entero | Número de pasajeros abordados en ese despacho (variable agregada a demanda diaria `pasajeros_origen`). |

Nota. Esquema verificado directamente sobre `data/raw/operacion_pasajeros.parquet`. Elaboración propia a partir del diccionario de datos de la Superintendencia de Transporte [-@supertransporte2026].

## Fuentes de datos

El módulo integra tres fuentes oficiales de Colombia y un archivo de parámetros operativos, todos trazables y reproducibles mediante los scripts de `modulo1_demanda/src/`:

1. **Operación de pasajeros y despacho de vehículos por carretera** [@supertransporte2026], descargada en formato Parquet (`data/raw/operacion_pasajeros.parquet`) mediante `src/extract_data.py`. Registra fecha de despacho, terminal, municipios de origen y destino (código DIVIPOLA), tipo de despacho (`ORIGEN` o `TRANSITO`), clase de vehículo, número de despachos y pasajeros transportados.
2. **Codificación DIVIPOLA** [@dane2025], descargada en `data/processed/divipola.csv` mediante `src/eda_utils.py`. Provee los nombres oficiales de municipios y departamentos y sus coordenadas geográficas (WGS84), con las que se calcula la distancia geodésica entre origen y destino (`dist_linea_recta_km`).
3. **Calendario y variables exógenas deterministas** (`src/calendario.py`):
   * Festivos oficiales de 2021 a 2027, generados a partir de la Ley 51 de 1983 [@ley51_1983] y del cálculo de la fecha de Pascua (`data/processed/festivos.csv`, 125 fechas únicas tras consolidar el `2025-06-30`, cuando coincidieron *Sagrado Corazón de Jesús* y *San Pedro y San Pablo*).
   * Semana de receso escolar de octubre, definida por el Decreto 1373 de 2007 [@decreto1373_2007].
   * Todas las variables de calendario (`sin/cos` semanal y anual, fin de semana, festivo, víspera, puente, Semana Santa, receso escolar y temporadas) son deterministas y se conocen con $\ge 30$ días de anticipación, de modo que no introducen fuga de información.
4. **Parámetros operativos y normativa** (`configs/operacion.yaml`): capacidades nominales (`BUS = 40`, `BUSETA = 28`, `MICROBUS = 16` sillas), costos diarios en pesos, jornada ordinaria según el artículo 161 del Código Sustantivo del Trabajo [@cst1951], modificado por la Ley 2101 de 2021 [@ley2101_2021] y por el artículo 11 de la Ley 2466 de 2025 [@ley2466_2025] (42 h/semana desde el 15 de julio de 2026; 8 h/día ordinarias; descanso semanal, art. 172; vacaciones, art. 186), y gestión de la fatiga según la metodología de los Planes Estratégicos de Seguridad Vial [@res40595_2022].

## Conjunto de datos final y análisis exploratorio

A partir de la auditoría de calidad y del análisis exploratorio (`notebooks/01` a `04b`), se congelaron las reglas que resume la @tbl-m1-reglas. El conjunto definitivo tiene 853 rutas activas (238 con par de regreso exacto) y 1,294,001 filas diarias válidas.

Tabla: Reglas de depuración y congelamiento del conjunto de datos definitivo del módulo 1 {#tbl-m1-reglas}

| Decisión | Regla aplicada | Justificación técnica |
|---|---|---|
| **Separación `ORIGEN` vs. `TRANSITO`** | La variable objetivo es `pasajeros_origen` (despachos tipo `ORIGEN`); `pasajeros_transito` se conserva como covariable histórica. | Evita el doble conteo de vehículos que pasan por terminales intermedias. |
| **Tres bloques continuos válidos** | `B1_2021_2023` (`2021-01-01`–`2023-12-31`), `B2_2025` (`2025-01-01`–`2025-11-29`) y `B3_2026` (`2026-01-01`–`2026-03-30`). | Excluye el hueco estructural de 2024 (~99 % faltante), el corte de dic-2025 y el mes parcial abr-2026, sin cruzar fronteras de bloque al calcular rezagos o ventanas. |
| **Selección de rutas estrictamente previa a la prueba** | $\ge 500$ días `ORIGEN` y media $\ge 25$ pax/día en `B1`, más $\ge 180$ días `ORIGEN` en `2025-01-01..2025-09-30` (antes de abrir `W1`). | Elimina cualquier fuga de información del periodo de prueba. Universo final congelado: **853 rutas** (238 con par de regreso exacto). |
| **Exclusión de autobucles** | Se excluyen rutas con `divipola_origen == divipola_destino`. | Elimina 5 rutas con distancia `0.0 km` (Pitalito, Valledupar, Apartadó, Neiva, Montería) que distorsionaban el conteo de pares bidireccionales. |
| **Exclusión de 5 anomalías DIVIPOLA** | Excluidas: `76001_47570` (Cali→Puebloviejo), `76001_08141` (Cali→Candelaria Atl.), `76001_70713` (Cali→San Onofre), `41298_08078` (Garzón→Baranoa), `41298_08433` (Garzón→Malambo). | Errores de homonimia o codificación municipal: trayectos de 712–968 km servidos masivamente en camioneta o microbús con 6–11 pax/despacho. |
| **Días sin registro vs. ceros anómalos** | `pasajeros_origen` preserva `NULL` cuando `dia_sin_registro_origen == 1`, y se marca `dia_anomalo_cero_pax = 1` cuando `despachos_origen > 0` y `pasajeros_origen == 0`. | Evita evaluar fallas de transmisión como demanda cero (p. ej., caída de reporte en Medellín del 17 al 30 de marzo de 2026 y en Bogotá el 12 de marzo de 2026). |

Nota. Elaboración propia a partir de `src/build_dataset.py` y de los datos de la Superintendencia de Transporte [-@supertransporte2026] y del DANE [-@dane2025].

El diagnóstico exploratorio fundamentó las decisiones de modelado y de calendario:

* La @fig-m1-cobertura muestra la cobertura mensual del registro histórico y confirma el hueco estructural de 2024 que obligó a segmentar el conjunto en tres bloques continuos (`B1`, `B2`, `B3`), mientras que la @fig-m1-series ilustra la dinámica diaria de demanda en corredores representativos de distinto volumen.
* El contraste de hipótesis se calculó sobre siete rutas representativas durante 2021–2023. La @fig-m1-hipotesis muestra algunos de esos patrones: perfil semanal por sentido (H1 y H5), comparación de festivos y puentes (H2) y perfil mensual de tres rutas (H3). Los resultados respaldan descriptivamente H1, H2 y H5. Para H3, el aumento es claro en fin de año y frecuente en Semana Santa, pero débil en junio–julio. En H4 se observa una caída coincidente con el Paro Nacional y promedios más altos en 2022–2023 que en 2021; esto no permite concluir que se recuperó el nivel prepandemia porque el análisis no incluye una referencia de 2019.
* La @fig-m1-stl presenta la tendencia y la estacionalidad semanal estimadas con STL (periodo 7) para **las siete rutas**, no solo para Bogotá–Cali. La tendencia suavizada termina por encima de su nivel inicial en seis rutas; los cambios entre sus extremos van de +32,35 % a +309,45 %, mientras que Ibagué → Bogotá registra −4,13 % (@tbl-m1-stl-rutas). El perfil mensual normalizado de la @fig-m1-estacionalidad-anual complementa este análisis: los aumentos de diciembre se distinguen especialmente en Bogotá → Villavicencio, Bogotá → Ibagué, Bogotá → Cali y Cali → Bogotá, pero el patrón no es idéntico en todos los corredores. La @fig-m1-acf, calculada para dos rutas representativas, permite inspeccionar la autocorrelación hasta 42 días y los rezagos semanales 7, 14, 21 y 28, que sirven como referencia para probar ventanas históricas de 28 y 56 días.
* Finalmente, la @fig-m1-pareto evidencia la concentración del error acumulado en las rutas de mayor volumen, lo que motivó la auditoría de anomalías DIVIPOLA y el enfoque de modelos globales capaces de compartir información entre rutas.

![Cobertura mensual de registros y hueco estructural de 2024](figuras/m1_eda_01_cobertura_mensual.png){#fig-m1-cobertura}

Nota. Cobertura mensual de despachos `ORIGEN` y delimitación de los bloques continuos (`B1`, `B2`, `B3`). Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

![Series diarias de demanda de las rutas representativas analizadas](figuras/m1_eda_06_series_rutas.png){#fig-m1-series}

Nota. Evolución diaria de pasajeros `ORIGEN` en corredores representativos de alta y media demanda. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

![Contraste descriptivo de las hipótesis de demanda](figuras/m1_eda_07_hipotesis_demanda.png){#fig-m1-hipotesis}

Nota. Perfiles semanales por sentido (H1 y H5), comparación de festivos y puentes con días ordinarios del mismo día de semana (H2) y perfiles mensuales (H3). La evidencia de H4 se resume en la tabla de contraste de hipótesis. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

![Tendencia y estacionalidad semanal de las siete rutas](figuras/m1_eda_08_stl_tendencia_estacionalidad_todas_rutas.png){#fig-m1-stl}

Nota. Descomposición STL con periodo 7 para cada ruta, mostrando la tendencia suavizada y el componente semanal durante 2021–2023. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

![Perfil de estacionalidad anual por ruta](figuras/m1_eda_08b_estacionalidad_anual_todas_rutas.png){#fig-m1-estacionalidad-anual}

Nota. Promedios mensuales normalizados por la media de cada año y ruta. La figura permite comparar la forma del calendario anual, no los volúmenes absolutos entre rutas. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

Tabla: Resumen de tendencia STL y amplitud del componente semanal por ruta {#tbl-m1-stl-rutas}

| Ruta | Tendencia inicial (pasajeros/día) | Tendencia final (pasajeros/día) | Cambio entre extremos | Amplitud semanal (pasajeros) |
|---|---:|---:|---:|---:|
| Medellín → Rionegro | 1.496,59 | 3.421,61 | **+128,63 %** | 655,46 |
| Bogotá → Villavicencio | 827,90 | 2.216,91 | **+167,78 %** | 235,20 |
| Villavicencio → Bogotá | 2.124,92 | 2.812,43 | **+32,35 %** | 415,28 |
| Bogotá → Ibagué | 644,67 | 2.639,59 | **+309,45 %** | 393,97 |
| Ibagué → Bogotá | 1.835,93 | 1.760,06 | **−4,13 %** | 440,46 |
| Bogotá → Cali | 845,71 | 1.933,77 | **+128,66 %** | 167,56 |
| Cali → Bogotá | 998,43 | 1.728,53 | **+73,13 %** | 86,09 |

Nota. La tendencia inicial y final corresponden a los extremos del componente suavizado estimado con STL; el cambio porcentual no debe interpretarse como una tasa de crecimiento constante. La amplitud semanal es la diferencia entre el mayor y el menor promedio del componente estacional semanal. Elaboración propia.

![Funciones de autocorrelación ACF y PACF](figuras/m1_eda_09_acf_pacf.png){#fig-m1-acf}

Nota. ACF y PACF hasta 42 días para dos rutas representativas. Los picos en múltiplos de 7 días permiten inspeccionar la periodicidad semanal en esos corredores. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

### Contraste de las hipótesis sobre la demanda

Para contrastar las hipótesis se analizaron siete rutas representativas a lo largo de 2021–2023 (1.095 días por ruta). Las comparaciones son descriptivas: permiten identificar patrones repetidos, pero no constituyen pruebas de significancia ni demuestran causalidad. La @tbl-m1-hipotesis resume la evidencia y la conclusión para cada hipótesis.

Tabla: Resultados del contraste descriptivo de H1–H5 en las siete rutas {#tbl-m1-hipotesis}

| Hipótesis | Evidencia observada | Conclusión |
|---|---|---|
| **H1. Patrón semanal** | La media de viernes a domingo supera la de martes y miércoles en **6 de 7 rutas**; la mediana del aumento es **4,48 %**. Medellín → Rionegro es la única excepción (**−0,15 %**). | **Respaldada descriptivamente.** El patrón aparece en la mayoría de las rutas, aunque su intensidad varía. |
| **H2. Festivos y puentes** | Al comparar con días ordinarios del mismo día de semana, el promedio aumenta en **6 de 7 rutas**; la mediana es **9,75 %**. Bogotá → Ibagué registra el mayor aumento (**31,79 %**); Medellín → Rionegro presenta **−1,92 %**. | **Respaldada descriptivamente.** El aumento es frecuente, pero no uniforme entre corredores. |
| **H3. Temporadas del año** | Fin de año/Reyes: **14 de 14** comparaciones positivas, mediana **+57,72 %**. Semana Santa: **17 de 21** positivas, mediana **+22,44 %**. Junio–julio: **12 de 21** positivas, mediana **+1,07 %**. | **Respaldo desigual.** Es claro para fin de año, razonable para Semana Santa y débil para junio–julio. Este último periodo es una aproximación general a las vacaciones escolares. |
| **H4. Evolución de 2021 y años posteriores** | El promedio de octubre–diciembre de 2021 supera al de enero–marzo en **6 de 7 rutas**. Durante el Paro Nacional la media cae frente a las ventanas adyacentes en **las 7 rutas** (mediana: **−39,76 %**). La media de 2022–2023 supera la de 2021 en **las 7 rutas**, entre **16,93 % y 102,53 %**. | **Parcial / no concluyente respecto a la recuperación.** Los datos muestran la caída del paro y niveles posteriores más altos, pero no permiten afirmar recuperación frente a 2019 ni atribuir todos los cambios a la pandemia o al paro. |
| **H5. Diferencias entre ida y regreso** | En los tres pares, la ida viernes–sábado supera al resto de días: Bogotá–Villavicencio **+22,65 %**, Bogotá–Ibagué **+42,80 %** y Bogotá–Cali **+5,53 %**. En los regresos, domingo–lunes aumenta **+14,87 %**, **+27,69 %** y **+2,42 %**, respectivamente. | **Respaldada descriptivamente.** El patrón esperado aparece completo en los tres pares, con diferencias de intensidad. |

Nota. Comparaciones descriptivas sobre siete rutas, 2021–2023; los porcentajes son diferencias entre promedios, no pruebas de significancia. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].

**Cómo interpretar estos resultados.** H3 no debe leerse como una confirmación igual para todas las temporadas: junio–julio apenas se separa de su referencia. En H4, comparar 2022–2023 con 2021 describe la evolución dentro del periodo disponible, pero no equivale a medir la recuperación pospandemia. Además, las series de Bogotá ↔ Cali contienen 27 y 31 días sin registro, según el sentido, que se completaron con cero para construir la serie; esos ceros pueden afectar los promedios. Por estas razones, las conclusiones se expresan como patrones descriptivos y no como efectos causales.

![Diagnóstico de Pareto del error acumulado por ruta](figuras/m1_diag_01_top20_error_acumulado.png){#fig-m1-pareto}

Nota. Las 20 rutas con mayor contribución al error absoluto acumulado, base del diagnóstico de calidad y de anomalías. Elaboración propia.

## Protocolo de evaluación temporal (sin fuga)

Todos los modelos (ingenuo estacional, GLM Poisson global, GLM Poisson específico, MLP global, DeepAR optimizado y GRU global) comparten exactamente las mismas fronteras temporales, sin solapamiento, que resume la @tbl-m1-particion.

Tabla: Particiones temporales del módulo 1 {#tbl-m1-particion}

| Partición | Periodo | Uso |
|---|---|---|
| Entrenamiento `B1` | 2021-01-01 a 2023-12-31 | Ajuste de parámetros |
| (Hueco 2024) | 2024 | Excluido (~99 % faltante) |
| Entrenamiento `B2` | 2025-01-01 a 2025-07-31 | Ajuste de parámetros |
| Validación | 2025-08-01 a 2025-09-30 | Hiperparámetros, parada temprana y calibración de intervalos |
| Prueba `W1` (30 días) | 2025-10-01 a 2025-10-30 | Receso escolar |
| Prueba `W2` (30 días) | 2025-10-31 a 2025-11-29 | Puentes festivos de noviembre |
| (Corte dic-2025) | 2025-12 | Excluido |
| Prueba `W3` (30 días) | 2026-03-01 a 2026-03-30 | Operación reciente (puente de San José y Semana Santa) |

Nota. Elaboración propia.

Las métricas (MAE, RMSE, MASE, pérdida cuantílica y cobertura de los intervalos al 80 % y 90 %) se calculan exclusivamente sobre días con reporte válido (`dia_sin_registro_origen == 0` y `dia_anomalo_cero_pax == 0`). En los modelos neuronales basados en ventanas (MLP y GRU) se descarta cualquier ventana cuyo horizonte futuro de 30 días contenga al menos un día sin reporte válido.

**Evaluación con origen rodante:** las tres ventanas de prueba (`W1`, `W2` y `W3`) implementan un esquema de **origen rodante discreto con múltiples orígenes temporales** ($t_1 = \text{2025-09-30}$, $t_2 = \text{2025-10-30}$ y $t_3 = \text{2026-02-28}$) sin solapamiento entre horizontes. En cada origen $t_k$, cada modelo recibe únicamente los 56 días históricos previos y el calendario futuro conocido para proyectar $h = 1,\dots,30$ días con los parámetros ya congelados tras entrenamiento y validación. El número de orígenes se restringe a tres cortes limpios debido a las discontinuidades estructurales del registro (el hueco de 2024 y el corte de diciembre de 2025), seleccionando orígenes que ponen a prueba tres regímenes operativos distintos: receso escolar (`W1`), puentes festivos (`W2`) y operación reciente con Semana Santa (`W3`).

## Modelos y fundamentación matemática

Primero se presentan los fundamentos comunes a las tres redes del módulo y después cada modelo.

### Fundamentos de las redes: neurona, activaciones y entrenamiento

1. **Neurona artificial y capa afín.** Una capa densa transforma un vector de entrada $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$ mediante pesos $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, sesgo $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ y una función de activación no lineal $\phi$:
   $$\mathbf{h} = \phi(\mathbf{W}\mathbf{x} + \mathbf{b})$$
2. **Funciones de activación empleadas:**
   * **ReLU** (capas ocultas del MLP): $\text{ReLU}(z) = \max(0, z)$; no se satura para $z > 0$ y reduce el desvanecimiento del gradiente.
   * **Sigmoide** (compuertas de actualización y reinicio de la GRU): $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$; pondera el flujo de memoria.
   * **Tangente hiperbólica** (estado candidato de la GRU): $\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} \in (-1, 1)$; centra las representaciones recurrentes.
   * ***Softplus*** (cabeza cuantílica monótona del MLP y la GRU): $\text{softplus}(z) = \log(1 + e^{z}) > 0$; garantiza incrementos positivos entre cuantiles consecutivos.
3. **Retropropagación y optimización.** Dada una pérdida diferenciable $\mathcal{L}(\boldsymbol{\theta})$, los gradientes $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ se calculan con la regla de la cadena (retropropagación a través del tiempo en las redes recurrentes) y los pesos se actualizan con **AdamW** [@loshchilov2019], que desacopla el decaimiento de pesos ($\lambda$) de los momentos adaptativos de primer y segundo orden:
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^{\odot 2}, \quad \boldsymbol{\theta}_t = (1 - \eta\lambda)\boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
4. **Regularización y estabilidad.** Se combinan *dropout* [@srivastava2014], decaimiento de pesos, recorte de la norma del gradiente, reducción de la tasa de aprendizaje cuando la validación se estanca y parada temprana sobre la pérdida de validación.

### Ingenuo estacional

Para cada horizonte $h \in \{1,\dots,30\}$, proyecta el valor observado más reciente del mismo día de la semana disponible en el origen $t$:
$$\hat{y}_{r,t+h} = y_{r,\, t+h - 7\lceil h/7 \rceil}$$
Define la cota mínima de desempeño y el denominador del MASE [@hyndman2006], calculado sobre entrenamiento ($\text{MAE}_{\text{naive, train}} = 63.9633$ pasajeros con rezago de 7 días).

### Modelos de referencia: GLM Poisson global y específico por ruta

La demanda diaria de pasajeros es un conteo no negativo ($y \ge 0$) con asimetría positiva. Se ajusta un modelo lineal generalizado de Poisson [@mccullagh1989] con enlace logarítmico y regularización $L_2$:
$$\log \mathbb{E}[y_{r,t+h} \mid \mathbf{x}_{r,t+h}] = \beta_0 + \mathbf{w}^\top \mathbf{x}_{r,t+h}, \qquad \min_{\beta_0,\mathbf{w}} \frac{1}{N}\sum_{i=1}^N \left(\hat{\mu}_i - y_i \log \hat{\mu}_i\right) + \frac{\alpha}{2}\|\mathbf{w}\|_2^2$$

* **Predictores estrictamente causales:** rezagos $\ge 30$ días (`log_lag_35..56`), medias y desviaciones móviles rezagadas 30 días, armónicos semanal y anual, indicadores de calendario y día de la semana y del mes.
* **Variante global:** un único modelo para las 853 rutas (codificación *one-hot* de `ruta_id`, $\alpha = 10^{-3}$).
* **Variante específica (mejor referencia):** un modelo independiente por cada una de las 853 rutas ($\alpha = 0.2$, `max_iter = 1000`, todas convergieron).
* **Intervalos probabilísticos:** calibración empírica de residuos estandarizados en escala `log1p`, normalizados por la dispersión histórica de cada ruta (estimada en entrenamiento) y agrupados por tercil de volumen, con corrección de muestra finita en validación.

### Red neuronal 1: MLP global con rezagos y cuantiles

Modelo global que aprende representaciones compartidas entre las 853 rutas con una ventana histórica fija de $W = 56$ días y entrega directamente los 6 cuantiles (P05, P10, P50, P75, P90, P95) de los 30 días futuros. La @fig-m1-mlp muestra su arquitectura: la historia aplanada ($56 \times 4 = 224$ valores), la distancia y un *embedding* de 16 dimensiones de la ruta entran a tres capas densas (512, 256 y 128 unidades, ReLU y *dropout* de 0.20); la salida lineal ($6 \times 30$) se vuelve monótona por construcción ($q_0$ libre, $q_k = q_{k-1} + \text{softplus}(\Delta_k)$).

![Arquitectura del MLP global con rezagos (853 rutas, 324,996 parámetros)](figuras/m1_mlp_arquitectura.png){#fig-m1-mlp}

Nota. Conteo exacto sobre el universo congelado de 853 rutas (`embedding` de 16 dimensiones + capas densas 512–256–128 + salida cuantílica de 180 valores). Elaboración propia (`src/mlp/model.py`).

* **Justificación de la pérdida por naturaleza de conteo y derivación probabilística:** la variable objetivo `pasajeros_origen` es un **conteo entero no negativo** ($y \in \mathbb{Z}_{\ge 0}$) fuertemente asimétrico a la derecha y sobredisperso ($\text{Var}(y) \gg \mathbb{E}[y]$). Minimizar el error cuadrático medio (MSE, equivalente a máxima verosimilitud gaussiana con varianza constante) admite predicciones negativas, ignora la heterocedasticidad entre rutas pequeñas y corredores masivos, y penaliza de forma desproporcionada los días pico. Para respetar la naturaleza de conteo se adoptaron dos familias coherentes: (a) verosimilitudes discretas de conteo —Poisson en el GLM [@mccullagh1989] y Binomial Negativa en DeepAR [@salinas2020], que parametriza explícitamente la sobredispersión—, y (b) **pérdida cuantílica (*pinball*)** [@koenker1978] sobre el objetivo transformado $z = \log(1 + y)$ en el MLP y la GRU, cuya transformación estabiliza la varianza y garantiza no negatividad al invertir ($\hat{y} = \max(e^{\hat{z}} - 1, 0)$):
  $$\mathcal{L}_{\text{pinball}}(z, \hat{q}_\tau) = \rho_\tau(z - \hat{q}_\tau) = \max\big(\tau(z - \hat{q}_\tau),\; (\tau - 1)(z - \hat{q}_\tau)\big)$$
  Probabilísticamente, minimizar la pérdida *pinball* equivale a maximizar la log-verosimilitud de una **distribución de Laplace asimétrica** (ALD, por sus siglas en inglés) [@yu2001] con parámetro de localización $\mu$, escala $\sigma > 0$ y asimetría $\tau \in (0, 1)$:
  $$p(z \mid \mu, \sigma, \tau) = \frac{\tau(1-\tau)}{\sigma}\exp\!\left(-\frac{\rho_\tau(z - \mu)}{\sigma}\right) \implies -\log p(z \mid \mu, \sigma, \tau) = \text{const.} + \frac{1}{\sigma}\rho_\tau(z - \mu)$$
  Por tanto, el estimador de máxima verosimilitud $\hat{\mu} = \hat{q}_\tau$ coincide con el minimizador de la pérdida cuantílica y entrega directamente los cuantiles operativos necesarios para el dimensionamiento de flota.
* **Parámetros entrenables y diseño experimental:** 324,996 parámetros entrenados con 30 semillas sobre las 853 rutas. El MLP se fijó con arquitectura estándar (`512–256–128`, *dropout* = 0.20, AdamW, `patience = 10`) como primera línea base neuronal, reservando la búsqueda sistemática de hiperparámetros para las arquitecturas secuenciales (GRU y DeepAR). La @fig-m1-mlp-curvas muestra sus curvas de entrenamiento y validación junto con la época mediana de parada temprana (época 33, rango 9–88).
* **Fortaleza y limitación:** logra buena cobertura empírica (IC80 = 82.8 %, IC90 = 90.5 %), pero **no recibe covariables futuras de calendario**, lo que limita su precisión puntual en festivos y cambios de día de la semana.

![Curvas de entrenamiento y validación del MLP global (30 semillas)](figuras/m1_mlp_curvas_entrenamiento.png){#fig-m1-mlp-curvas}

Nota. Pérdida cuantílica estandarizada en entrenamiento y validación para las 30 semillas del MLP global, señalando la mediana y el rango intercuartílico de la parada temprana (`patience = 10`). Elaboración propia (`results/mlp/historial_entrenamiento.csv`).

### Red neuronal 2: GRU global codificador–decodificador con covariables futuras

Para superar la limitación del MLP sin perder el aprendizaje global entre rutas se diseñó `GRUGlobalCuantiles`, la arquitectura ganadora, representada en la @fig-m1-gru-arq. Un codificador GRU recorre los 56 días de historia, concatenados en cada paso con el contexto de la ruta (*embedding* de 16 dimensiones y distancia); un decodificador GRU recibe en cada uno de los 30 pasos futuros las 12 covariables de calendario y produce, tras `LayerNorm`, *dropout* y una capa lineal, los 6 cuantiles monótonos (*softplus* y suma acumulada).

* **Ecuaciones de la celda GRU** [@cho2014]: las compuertas de actualización ($z_t$) y de reinicio ($r_t$) modelan dependencias secuenciales con menos parámetros que una LSTM:
  $$z_t = \sigma(W_z x_t + U_z h_{t-1}), \quad r_t = \sigma(W_r x_t + U_r h_{t-1}), \quad \tilde{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1})), \quad h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$
* **Ventaja sobre el MLP:** inyecta las **12 covariables deterministas de calendario futuro** paso a paso en el decodificador y, con la configuración ganadora (`gru_h128_l1_d15_lr1e3`), usa apenas **134,038 parámetros** (2.4 veces menos que el MLP).
* **Protocolo de optimización** (`configs/gru_search.yaml` y `notebooks/07b_gru_colab_gpu.ipynb`): búsqueda de **8 configuraciones** en GPU sobre validación (agosto y septiembre de 2025), seguida del entrenamiento final con **30 semillas** (42 a 71).

![Arquitectura GRU global codificador–decodificador con salida cuantílica monótona](figuras/m1_gru_arquitectura.png){#fig-m1-gru-arq}

Nota. Configuración ganadora `gru_h128_l1_d15_lr1e3`, con 134,038 parámetros. Elaboración propia (`src/gru/model.py`).

### Red neuronal 3: DeepAR probabilístico autorregresivo

Para contrastar la predicción directa de cuantiles con un modelo probabilístico paramétrico autorregresivo de la literatura se implementó DeepAR [@salinas2020] con verosimilitud **binomial negativa**, adecuada para conteos sobredispersos:
$$p(y_{r,t} \mid \mu_{r,t}, \alpha_{r,t}) = \frac{\Gamma\left(y_{r,t} + \alpha_{r,t}^{-1}\right)}{\Gamma(y_{r,t}+1)\,\Gamma(\alpha_{r,t}^{-1})} \left(\frac{1}{1+\alpha_{r,t}\mu_{r,t}}\right)^{\alpha_{r,t}^{-1}} \left(\frac{\alpha_{r,t}\mu_{r,t}}{1+\alpha_{r,t}\mu_{r,t}}\right)^{y_{r,t}}$$
En cada paso $t$, una red recurrente condicionada por el *embedding* de la ruta, las variables estáticas y las covariables futuras de calendario estima $(\mu_{r,t}, \alpha_{r,t})$ mediante activaciones *softplus*; en la inferencia a 30 días realiza **muestreo Monte Carlo autorregresivo** (cada muestra simulada alimenta el paso siguiente) para extraer los 6 cuantiles. La @fig-m1-deepar-arq resume la arquitectura.

![Arquitectura de DeepAR optimizado](figuras/m1_deepar_arquitectura.png){#fig-m1-deepar-arq}

Nota. Configuración del ensayo 11 de la búsqueda, con 85,954 parámetros. Elaboración propia (`src/deepar/model.py`).

* **Optimización bayesiana** con Optuna [@akiba2019] y el algoritmo *Tree-structured Parzen Estimator* (TPE) [@bergstra2011] (12 ensayos en GPU sobre validación autorregresiva): la configuración ganadora (ensayo 11, `configs/deepar_optimizado.yaml`) usa **una sola capa recurrente**, `hidden_size = 64`, `embedding_dim = 32`, `dropout = 0.052`, `lr = 9.94e-4`, `weight_decay = 4.96e-5`, `batch_size = 256` y `grad_clip = 1.77`, para un total de **85,954 parámetros entrenables** (pérdida cuantílica promedio en validación autorregresiva: 14.97; MAE de validación: 52.15). Como en la GRU, la búsqueda favoreció **una capa recurrente** sobre dos (los 3 mejores ensayos usan `num_layers = 1` y `hidden_size = 64`).
* **Curvas de aprendizaje y parada temprana** (30 semillas, 42 a 71): la @fig-m1-deepar-curvas muestra la convergencia de la log-verosimilitud negativa en entrenamiento y validación junto con la parada temprana (mediana en la época 12, rango 7–23).

![Curvas de entrenamiento y validación de DeepAR optimizado (30 semillas)](figuras/m1_deepar_curvas_entrenamiento.png){#fig-m1-deepar-curvas}

Nota. Log-verosimilitud negativa binomial negativa en entrenamiento y validación para las 30 semillas, indicando la mediana y el rango intercuartílico donde actuó la parada temprana. Elaboración propia (`results/deepar_optimizado/historial_entrenamiento.csv`).

## Desempeño y optimización

### Modelos de referencia

La @tbl-m1-referencia presenta el desempeño de los modelos de referencia sobre todas las observaciones válidas de prueba (73,495 observaciones en `W1`, `W2` y `W3`; 853 rutas).

Tabla: Desempeño de los modelos de referencia sobre el conjunto de prueba completo {#tbl-m1-referencia}

| Modelo | Segmento | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80 % | IC 90 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Ingenuo estacional** | Global (días 1–30) | 65.98 | 167.88 | 1.0315 | — | — | — | — |
| **GLM Poisson global** | Global (días 1–30) | 62.00 | 153.59 | 0.9693 | 31.00 | 18.42 | 77.22 % | 87.71 % |
| **GLM Poisson específico (por ruta)** | Global (días 1–30) | **56.87** | **139.12** | **0.8891** | **28.44** | **15.96** | 76.75 % | 87.66 % |
| GLM Poisson específico | Horizonte días 1–7 | 62.69 | 146.80 | 0.9801 | 31.34 | 16.47 | 74.14 % | 85.10 % |
| GLM Poisson específico | Horizonte días 8–14 | 56.50 | 137.50 | 0.8834 | 28.25 | 16.48 | 77.36 % | 88.45 % |
| GLM Poisson específico | Horizonte días 15–30 | 54.40 | 136.24 | 0.8505 | 27.20 | 15.50 | 77.65 % | 88.47 % |

Nota. 853 rutas y 73,495 observaciones válidas. Elaboración propia (`results/metricas_referencia.csv`).

### Búsqueda de hiperparámetros de la GRU global

La @tbl-m1-busqueda y la @fig-m1-busqueda resumen las 8 arquitecturas evaluadas en validación (agosto y septiembre de 2025, semilla 42). Se confirma un hallazgo de **parsimonia**: la arquitectura de **una sola capa GRU** (`hidden = 128`, 134,038 parámetros) superó en pérdida de validación (0.05234) y MAE (49.90) a configuraciones hasta **9.4 veces más grandes** (1,259,678 parámetros), entrenando en un tercio del tiempo.

Tabla: Búsqueda de hiperparámetros de `GRUGlobalCuantiles` en validación {#tbl-m1-busqueda}

| Configuración | `hidden` | Capas | Dropout | LR | Embed | # Parámetros | Mejor época | Val Pinball | Val MAE | Val IC90 | Tiempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gru_h128_l1_d15_lr1e3` (ganadora)** | **128** | **1** | **0.15** | **0.0010** | **16** | **134,038** | **26** | **0.05234** | **49.90** | **88.58 %** | **148.2** |
| `gru_h256_l2_d30_lr5e4` | 256 | 2 | 0.30 | 0.0005 | 24 | 1,259,678 | 23 | 0.05256 | 49.92 | 87.46 % | 457.6 |
| `gru_h192_l2_d25_lr1e3` | 192 | 2 | 0.25 | 0.0010 | 24 | 728,670 | 15 | 0.05258 | 51.18 | 87.45 % | 721.2 |
| `gru_h128_l2_d20_lr1e3` | 128 | 2 | 0.20 | 0.0010 | 16 | 332,182 | 21 | 0.05262 | 50.37 | 88.08 % | 185.6 |
| `gru_h128_l2_d30_lr1e3` | 128 | 2 | 0.30 | 0.0010 | 16 | 332,182 | 25 | 0.05299 | 50.62 | 88.33 % | 204.9 |
| `gru_h128_l2_d20_lr5e4` | 128 | 2 | 0.20 | 0.0005 | 16 | 332,182 | 30 | 0.05300 | 50.08 | 87.64 % | 205.3 |
| `gru_h64_l1_d10_lr1e3` | 64 | 1 | 0.10 | 0.0010 | 16 | 49,238 | 27 | 0.05303 | 51.05 | 89.71 % | 131.3 |
| `gru_h64_l2_d20_lr1e3` | 64 | 2 | 0.20 | 0.0010 | 16 | 99,158 | 30 | 0.05315 | 50.51 | 88.81 % | 150.0 |

Nota. Búsqueda en GPU sobre validación (agosto y septiembre de 2025), semilla 42. Elaboración propia (`results/gru/busqueda_hiperparametros.csv`).

![Resultados de la búsqueda de hiperparámetros de la GRU](figuras/m1_gru_busqueda_hiperparametros.png){#fig-m1-busqueda}

Nota. Pérdida cuantílica en validación, número de parámetros y tiempo de cómputo de las 8 configuraciones evaluadas. Elaboración propia.

### Estabilidad entre 30 semillas

La @tbl-m1-semillas reporta la variabilidad entre 30 semillas independientes (58,680 observaciones válidas en ventanas de 30 días) de los **tres modelos neuronales**. La GRU presenta una desviación estándar entre semillas **3 veces menor** (±0.65) que el MLP (±1.85) y DeepAR (±1.95), e incluso su peor semilla (55.92) supera al GLM específico (60.38) y a la mejor semilla de DeepAR (57.46). La @fig-m1-gru-curvas muestra la convergencia estable de las curvas de entrenamiento y validación de las 30 semillas de la GRU.

Tabla: Estabilidad entre 30 semillas de los tres modelos neuronales {#tbl-m1-semillas}

| Modelo (30 semillas) | # Parámetros | MAE (media ± de) | MAE [mín. – máx.] | RMSE (media ± de) | Pinball P90 (media ± de) | IC 80 % | IC 90 % | Entorno |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MLP global (reentrenado, 853 rutas)** | 324,996 | 76.13 ± 1.85 | [72.08 – 80.31] | 178.49 ± 5.09 | 20.81 ± 0.63 | 80.94 ± 1.07 % | 89.16 ± 0.74 % | GPU |
| **DeepAR optimizado** | **85,954** | 61.36 ± 1.95 | [57.46 – 66.39] | 142.02 ± 4.62 | 15.78 ± 0.95 | 77.31 ± 1.37 % | 86.26 ± 1.02 % | GPU |
| **GRU global (`gru_h128_l1_d15_lr1e3`)** | 134,038 | **54.41 ± 0.65** | **[52.87 – 55.92]** | **126.44 ± 1.58** | **13.76 ± 0.27** | **78.45 ± 0.97 %** | **87.36 ± 0.68 %** | GPU (103.5 min) |

Nota. Semillas 42 a 71; 58,680 observaciones válidas; «de» es la desviación estándar. Elaboración propia (`results/mlp/metricas_semillas.csv`, `results/deepar_optimizado/metricas_semillas.csv` y `results/gru/metricas_semillas.csv`).

![Curvas de entrenamiento y validación de la GRU global (30 semillas)](figuras/m1_gru_curvas_entrenamiento.png){#fig-m1-gru-curvas}

Nota. Pérdida cuantílica en entrenamiento y validación por época para las 30 semillas de `GRUGlobalCuantiles`, señalando la mediana (época 30, rango 19–45) y el rango intercuartílico de la parada temprana (`patience = 10`). Elaboración propia (`results/gru/historial_entrenamiento.csv`).

## Comparación final integrada

Todas las cifras de la @tbl-m1-final y de la @tbl-m1-desglose se evaluaron sobre exactamente las mismas **58,590 observaciones válidas** de 808 rutas (intersección uno a uno de ingenuo, GLM, MLP reentrenado, DeepAR optimizado y GRU, con valores reales idénticos y denominador del MASE de entrenamiento con rezago de 7 días = 63.9633 pasajeros).

Tabla: Comparación final de todos los modelos del módulo 1 sobre la muestra pareada {#tbl-m1-final}

| Modelo | Tipo | # Parámetros | MAE | RMSE | MASE | Pinball P50 | Pinball P90 | IC 80 % (anchura) | IC 90 % (anchura) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenuo estacional | Base | 0 | 69.81 | 166.70 | 1.0914 | — | — | — | — |
| GLM Poisson global | Referencia | ~900 | 65.57 | 153.17 | 1.0252 | — | — | — | — |
| GLM Poisson específico (por ruta) | Referencia | ~32,400 | 60.38 | 139.42 | 0.9440 | 30.19 | 16.42 | 77.40 % (182.2) | 88.14 % (257.0) |
| MLP global, ensamble (30 sem.) | Red densa | 324,996 | 73.71 | 174.44 | 1.1523 | 36.85 | 19.54 | 82.80 % (214.3) | 90.51 % (324.8) |
| DeepAR optimizado, ensamble (30 sem.) | Red autorregresiva | 85,954 | 59.58 | 138.79 | 0.9315 | 29.79 | 14.69 | 78.45 % (160.5) | 87.32 % (206.4) |
| **GRU global, ensamble (30 sem.)** | **Red secuencial** | **134,038** | **51.41** | **121.20** | **0.8037** | **25.70** | **12.82** | **80.60 % (158.1)** | **88.87 % (216.3)** |

Nota. 58,590 observaciones válidas de 808 rutas. Elaboración propia (`results/gru/comparacion_final_4modelos_modulo1.csv`).

Tabla: Desglose por ventana de prueba y bloque de horizonte sobre la muestra pareada {#tbl-m1-desglose}

| Dimensión | Segmento | GLM específico (MAE / P90) | MLP ensamble (MAE / P90) | DeepAR opt. (MAE / P90 / IC90) | **GRU ensamble (MAE / P90 / IC90)** |
|---|---|---:|---:|---:|---:|
| **Ventana** | `W1_Oct2025_Receso` | 58.49 / 16.00 | 67.25 / 18.59 | 56.46 / 13.82 / 86.53 % | **48.39 / 11.82 / 89.21 %** |
| **Ventana** | `W2_Nov2025_Puentes` | 62.69 / 16.63 | 64.67 / 15.75 | 58.27 / 13.22 / 86.77 % | **51.74 / 12.13 / 88.32 %** |
| **Ventana** | `W3_Mar2026_Reciente` | 60.05 / 16.76 | 96.30 / 26.30 | 66.22 / 18.11 / 89.29 % | **55.57 / 15.32 / 89.13 %** |
| **Horizonte** | Días 1–7 | 69.54 / 17.55 | 81.78 / 18.95 | 64.94 / **15.25** / 85.89 % | **63.50** / 15.52 / 83.41 % |
| **Horizonte** | Días 8–14 | 60.28 / 17.27 | 79.97 / 22.95 | 55.59 / 13.11 / 90.05 % | **49.33 / 12.18 / 90.82 %** |
| **Horizonte** | Días 15–30 | 56.43 / 15.55 | 67.45 / 18.30 | 58.99 / 15.14 / 86.75 % | **47.04 / 11.92 / 90.41 %** |

Nota. 58,590 observaciones válidas. Elaboración propia (`results/gru/comparacion_final_4modelos_modulo1.csv`).

### Síntesis de hallazgos

1. **Mejor modelo: GRU global codificador–decodificador.** Reduce el MAE un 13.7 % frente a DeepAR optimizado (51.41 frente a 59.58), un 14.9 % frente al GLM específico (60.38), un 30.3 % frente al MLP (73.71) y un 26.4 % frente al ingenuo (69.81), con MASE = 0.8037 (@tbl-m1-final y @fig-m1-boxplots).
2. **DeepAR optimizado, segundo lugar.** Con 85,954 parámetros supera al GLM específico en MAE (59.58 frente a 60.38), RMSE (138.79 frente a 139.42) y pérdida P90 (14.69 frente a 16.42, −10.5 %); le gana en **559 de 808 rutas (69.2 %)** y al MLP en **683 de 808 (84.5 %)**.
3. **Sesgo de exposición autorregresivo frente a predicción directa** (@tbl-m1-desglose y @fig-m1-ventanas). A corto plazo (días 1–7), DeepAR (MAE = 64.94; P90 = 15.25) compite casi a la par con la GRU (MAE = 63.50; P90 = 15.52); al proyectar recursivamente hasta los días 15–30, la acumulación de error degrada a DeepAR (MAE = 58.99, peor que el GLM con 56.43), mientras la GRU, que predice todo el horizonte de forma directa, alcanza su mejor precisión (MAE = 47.04; IC90 = 90.41 %).
4. **Dominancia por ruta y valor del calendario futuro.** La GRU vence a DeepAR en **542 de 808 rutas (67.1 %)**, al GLM específico en **675 (83.5 %)** y al MLP en **725 (89.7 %)**. En `W3_Mar2026_Reciente` (puente de San José y Semana Santa, @fig-m1-rutas), el MLP sin calendario futuro sube a MAE = 96.30, DeepAR a 66.22, y la GRU se mantiene en 55.57 con IC90 = 89.13 %.

![Diagramas de caja de 30 semillas (MLP, DeepAR y GRU frente al GLM)](figuras/m1_comparacion_boxplots_30_semillas.png){#fig-m1-boxplots}

Nota. Distribución del MAE y de la pérdida P90 a través de 30 semillas para MLP, DeepAR optimizado y GRU, con el GLM específico como referencia. Elaboración propia.

![MAE por ventana de prueba y bloque de horizonte](figuras/m1_comparacion_ventana_horizonte.png){#fig-m1-ventanas}

Nota. GLM específico, MLP, DeepAR optimizado y GRU por ventana (`W1`, `W2`, `W3`) y bloque de horizonte (1–7, 8–14, 15–30 días). Elaboración propia.

![Pronósticos a 30 días en rutas principales](figuras/m1_comparacion_rutas_ejemplo.png){#fig-m1-rutas}

Nota. P50 e intervalo IC90 de la GRU frente a DeepAR, GLM y MLP en corredores de alta demanda durante `W1` y `W3`. Elaboración propia.

La @fig-m1-horizonte-30 desagrega el error **día a día ($h = 1, \dots, 30$)** para todos los modelos sobre la muestra pareada. Todos presentan un pico en el día 1 asociado al cambio de régimen al abrir cada ventana (en particular `W3`), tras lo cual la GRU se estabiliza en torno a 41–56 pasajeros de MAE y 10–17 de Pinball P90 durante todo el mes, mientras DeepAR autorregresivo se degrada progresivamente a partir del día 15 hasta quedar por detrás del GLM en la última semana del horizonte.

![Error de pronóstico día a día (horizontes 1 a 30) por modelo](figuras/m1_error_horizonte_1_30.png){#fig-m1-horizonte-30}

Nota. MAE diario (izquierda) y pérdida cuantílica P90 diaria (derecha) para los horizontes $h = 1,\dots,30$ sobre la muestra pareada. Elaboración propia (`results/gru/error_por_dia_horizonte_1_30.csv`).

## Preguntas de negocio

Todos los cálculos usan `configs/operacion.yaml` y `src/flota.py` sobre la muestra pareada (58,590 observaciones, 808 rutas) y se reproducen con `python -m modulo1_demanda.src.preguntas_negocio`.

### Dimensionamiento de flota y sensibilidad (±10 %)

* **Formulación:**
  $$\text{Despachos}_{r,t} = \left\lceil \frac{\hat{D}_{r,t}}{C \cdot \rho} \right\rceil, \qquad \text{Vueltas/día}_r = \frac{H_{\text{op}}}{T_{\text{ciclo},r}}, \qquad \text{Vehículos}_{r,t} = \left\lceil \frac{\text{Despachos}_{r,t}}{\text{Vueltas/día}_r} \right\rceil$$
  donde $C = 40$ sillas (`BUS`), $\rho = 0.80$ (ocupación objetivo), $H_{\text{op}} = 16$ h/día y $T_{\text{ciclo},r} = 2\left(\frac{d_r \cdot 1.35}{55} + 1\right)$ (sin piso artificial en las vueltas por día).
* **Resultado en `W1`** (octubre de 2025, 760 rutas válidas, GRU P90, @fig-m1-flota):
  * **Cota unidireccional (cada sentido por separado):** promedio de **4,860.5 buses/día** (pico de 6,865), con costo operativo diario estimado de **4,053.0 millones de pesos**.
  * **Operación coordinada por corredor** (`dimensionar_corredor()`): al reutilizar la flota entre los sentidos A→B y B→A (`max(desp_ida, desp_regreso)` en los 238 pares con regreso), el requerimiento baja a **3,766.1 buses/día** (pico de 5,292), un ahorro de **1,094.4 buses/día (−22.5 %)**.
* **Sensibilidad ante ±10 %** (@fig-m1-sensibilidad): variar la demanda en ±10 % mueve la flota en **+8.74 % / −8.82 %** (±425 buses/día). El parámetro operativo más influyente es la **ventana de horas de operación** (−10 % → **+10.25 %** buses, +498 buses/día), seguido de la **ocupación objetivo o capacidad** (−10 % → **+9.71 %**) y del **tiempo de ciclo** (+10 % → **+9.20 %**).

![Flota y conductores diarios requeridos en W1 (30 días)](figuras/m1_negocio_01_flota_conductores_30d.png){#fig-m1-flota}

Nota. Vehículos y conductores requeridos por día en `W1` (octubre de 2025) con los pronósticos P50 y P90 de la GRU. Elaboración propia.

![Sensibilidad de la flota requerida ante variaciones de ±10 %](figuras/m1_negocio_02_sensibilidad_flota.png){#fig-m1-sensibilidad}

Nota. Cambio porcentual de la flota diaria ante variaciones de ±10 % en demanda, horas de operación, ocupación, capacidad y tiempo de ciclo. Elaboración propia.

### Conductores y normativa vigente

* **Formulación:**
  $$\text{Conductores}_{r,t} = \left\lceil \text{Vehículos}_{r,t} \cdot \frac{H_{\text{op}}}{J_{\max}} \cdot \frac{7}{D_{\text{sem}}} \cdot (1 + a) \right\rceil$$
  con $J_{\max} = 8$ h/día, $D_{\text{sem}} = 6$ días/semana y $a = 8\,\%$ de reserva por vacaciones e incapacidades (factor total: 2.52 conductores por bus).
* **Normativa colombiana aplicable:** artículo 161 del Código Sustantivo del Trabajo [@cst1951], modificado por la Ley 2101 de 2021 [@ley2101_2021] y por el artículo 11 de la Ley 2466 de 2025 [@ley2466_2025]: 8 horas diarias y 42 semanales desde el 15 de julio de 2026; descanso semanal (art. 172) y vacaciones (art. 186). Se complementa con la metodología de los Planes Estratégicos de Seguridad Vial [@res40595_2022] para la gestión de la fatiga y las pausas activas.
* **Resultado** (`W1`, GRU P90, @fig-m1-flota): **12,740.3 conductores/día** (pico de 17,781) con la cota unidireccional, o **9,918.0 conductores/día** (pico de 13,864) con coordinación por corredor (−22.2 %).

### Valor económico del pronóstico

La @tbl-m1-valor y la @fig-m1-valor evalúan el costo total de desajuste sobre las 58,590 observaciones válidas de prueba con los costos de `configs/operacion.yaml`: 45,000 pesos por pasajero sin atender y 480,000 pesos por vehículo-día ocioso.

Tabla: Valor económico del pronóstico y elección del cuantil sobre la muestra pareada {#tbl-m1-valor}

| Política de planeación | Pax sin atender | % demanda no atendida | Vehículos-día sobrantes | Costo no atendidos (M COP) | Costo ociosos (M COP) | **Costo total de desajuste (M COP)** |
|---|---:|---:|---:|---:|---:|---:|
| Ingenuo estacional (puntual) | 2,203,262 | 12.42 % | 19,944 | 99,146.8 | 9,573.1 | **108,719.9** |
| GLM específico — P50 | 1,650,202 | 9.30 % | 24,395 | 74,259.1 | 11,709.6 | **85,968.7** |
| GLM específico — P90 | 338,805 | 1.91 % | 84,727 | 15,246.2 | 40,669.0 | **55,915.2** |
| GLM específico — P95 | 180,651 | 1.02 % | 119,034 | 8,129.3 | 57,136.3 | **65,265.6** |
| DeepAR optimizado — P50 | 2,109,671 | 11.89 % | 14,927 | 94,935.2 | 7,165.0 | **102,100.2** |
| DeepAR optimizado — P75 | 968,413 | 5.46 % | 34,836 | 43,578.6 | 16,721.3 | **60,299.9** |
| DeepAR optimizado — P90 | 403,269 | 2.27 % | 65,519 | 18,147.1 | 31,449.1 | **49,596.2** |
| DeepAR optimizado — P95 | 229,482 | 1.29 % | 88,681 | 10,326.7 | 42,566.9 | **52,893.6** |
| GRU global — P50 | 1,370,773 | 7.73 % | 19,106 | 61,684.8 | 9,170.9 | **70,855.7** |
| GRU global — P75 | 569,668 | 3.21 % | 41,014 | 25,635.1 | 19,686.7 | **45,321.8** |
| **GRU global — P90 (óptimo)** | **230,202** | **1.30 %** | **71,690** | **10,359.1** | **34,411.2** | **44,770.3** |
| GRU global — P95 | 126,663 | 0.71 % | 95,878 | 5,699.8 | 46,021.4 | **51,721.3** |

Nota. M COP: millones de pesos colombianos. Elaboración propia (`results/preguntas_negocio/q3_valor_pronostico_gru_vs_glm.csv`).

**Conclusión operativa:** conviene dimensionar con el cuantil **P90** por la fuerte asimetría de costos: 45,000 pesos por pasajero × 32 sillas = 1.44 millones de pesos de pérdida por bus faltante, frente a 480,000 pesos por bus ocioso (relación 3:1). Aunque DeepAR P90 ya mejora al GLM (49,596.2 millones; ahorro de 6,319.0 millones, −11.3 %), **la GRU P90 es el óptimo económico (44,770.3 millones)**: ahorra 4,825.9 millones (−9.7 %) frente a DeepAR P90, 11,144.9 millones (−19.9 %) frente al GLM P90 y 63,949.6 millones (−58.8 %) frente al ingenuo estacional.

![Costo total de desajuste por política de planeación](figuras/m1_negocio_03_valor_pronostico_cop.png){#fig-m1-valor}

Nota. Descomposición del costo de desajuste (pasajeros no atendidos frente a flota ociosa), en millones de pesos, por modelo y cuantil. Elaboración propia.

La @fig-m1-costo-relativo muestra cómo cambia la política óptima de la GRU al variar la relación de costo relativo $r = c_{\text{bus faltante}} / c_{\text{bus ocioso}}$ entre 0.5 y 8.0 (con $c_{\text{bus ocioso}} = 480{,}000$ pesos/día): en línea con la solución analítica del problema del vendedor de periódicos ($\tau^* = r / (r + 1)$), conviene planear con **P50** solo si faltar cuesta menos que sobrar ($r < 0.9$), con **P75** en el rango intermedio ($0.9 \le r < 2.9$), con **P90** entre $2.9 \le r < 7.5$ —donde se ubica el escenario base $r = 3.0$— y con **P95** únicamente cuando el costo de quedarse corto supera 7.5 veces el costo de un vehículo ocioso (por ejemplo, en rutas con penalización contractual estricta o alta pérdida de fidelidad).

![Curva de decisión del cuantil óptimo según el costo relativo corto frente a sobrante](figuras/m1_negocio_04_curva_costo_relativo.png){#fig-m1-costo-relativo}

Nota. Costo total de desajuste de la GRU (en millones de COP) para los cuantiles P50, P75, P90 y P95 al variar la razón $r = c_{\text{bus faltante}} / c_{\text{bus ocioso}}$. Elaboración propia (`src/generar_figuras_blog.py`).

### Temporada alta frente a semana normal

La @tbl-m1-temporada cuantifica la brecha entre días normales y días pico en las dos temporadas altas observadas en las ventanas de prueba.

Tabla: Flota y conductores requeridos en temporada alta frente a operación normal (GRU P90) {#tbl-m1-temporada}

| Temporada alta evaluada | Buses/día normal | Buses/día pico | **Buses adicionales (prom. / pico máx.)** | **Conductores adicionales (prom. / pico máx.)** | Incremento |
|---|---:|---:|---:|---:|---:|
| **Semana de receso escolar (`W1`, oct. 2025)** | 4,544.7 | 5,729.0 | **+1,184.3 / +2,320.3** | **+2,981.0 / +5,835.6** | **+26.1 %** |
| **Puentes festivos (`W2`, nov. 2025)** | 4,340.5 | 4,833.4 | **+492.9 / +1,009.5** | **+1,234.4 / +2,532.9** | **+11.4 %** |

Nota. Elaboración propia (`results/preguntas_negocio/q4_temporada_alta_vs_normal.csv`).

**Recomendación:** cubrir la **demanda base permanente** (~4,340–4,545 buses unidireccionales; ~3,400–3,550 coordinados) con **flota propia** y absorber el pico estacional (+11.4 % a +26.1 %, concentrado en unos 8 días por mes) mediante **arrendamiento temporal o convenios de despacho con otras empresas** y turnos flexibles concertados según la Ley 2466 de 2025 [@ley2466_2025], para no inmovilizar capital en 1,184 a 2,320 vehículos ociosos el 73 % del mes.

## Limitaciones

1. **Pasajeros en terminal frente a pasajeros en vía:** la fuente registra los abordajes despachados desde la terminal (`ORIGEN`) y excluye a quienes suben en la carretera.
2. **Demanda censurada por la oferta:** en días de saturación, el registro captura los pasajeros efectivamente transportados (limitados por las sillas disponibles), no la demanda que quedó sin atender.
3. **Parámetros homogéneos:** los costos y tiempos de ciclo de `configs/operacion.yaml` son promedios del sector; calibrarlos por empresa refinaría el costo en pesos.

## Discusión del módulo y aprendizajes

La comparación sistemática sobre la muestra pareada de 58,590 observaciones permite evaluar con rigor qué aportó la red neuronal ganadora (`GRUGlobalCuantiles`) frente al mejor modelo estadístico de referencia (`GLM Poisson específico por ruta`) en cinco dimensiones:

1. **Precisión y calibración probabilística:** la GRU global reduce el MAE en **−14.9 %** (51.41 frente a 60.38), el RMSE en **−13.1 %** (121.20 frente a 139.42) y la pérdida cuantílica P90 en **−21.9 %** (12.82 frente a 16.42), venciendo al GLM en el **83.5 % de las rutas (675 de 808)**. Además, logra una calibración más fiel al nivel nominal (IC80 = 80.6 % e IC90 = 88.9 %) con intervalos **16 % más estrechos** que el GLM (216.3 frente a 257.0 pasajeros en IC90), lo que se traduce directamente en menos flota sobrante.
2. **Estabilidad entre 30 semillas:** la GRU muestra la menor variabilidad de todas las arquitecturas neuronales (MAE = 54.41 ± 0.65, desviación estándar 3 veces menor que la del MLP [±1.85] y DeepAR [±1.95]). Incluso su peor semilla individual (55.92) supera holgadamente al GLM específico (60.38) y a la mejor semilla de DeepAR (57.46).
3. **Costo computacional y parsimonia:** entrenar las 30 semillas de la GRU tomó 103.5 minutos en GPU (~3.4 minutos por semilla), frente a segundos en CPU para el GLM; sin embargo, la inferencia en vivo en CPU con `gru_global.pt` (134,038 parámetros) toma apenas **~26 ms por ruta**, viable para la aplicación web. La búsqueda demostró que una sola capa GRU (`hidden = 128`) supera a redes casi 10 veces más grandes.
4. **Interpretabilidad:** el GLM mantiene la ventaja de ofrecer coeficientes explícitos por covariable y ruta, útiles para auditoría regulatoria; la GRU intercambia esa transparencia lineal por representaciones no lineales compartidas (*embeddings* de ruta + estado oculto) capaces de capturar interacciones complejas entre calendario y estacionalidad.
5. **Impacto económico en negocio:** al pasar del GLM P90 a la GRU P90, el costo total de desajuste sobre las tres ventanas de prueba cae de 55,915.2 a **44,770.3 millones de COP** (ahorro de **11,144.9 millones, −19.9 %**), reduciendo simultáneamente los pasajeros no atendidos (de 1.91 % a 1.30 %) y los vehículos-día ociosos (de 84,727 a 71,690).

### Aprendizajes clave

* **La calidad de los datos y las fronteras temporales pesan tanto como la arquitectura:** detectar el hueco de 2024, separar `ORIGEN` de `TRANSITO`, eliminar 5 anomalías de homonimia DIVIPOLA y enmascarar días sin reporte evitó métricas distorsionadas y fugas silenciosas.
* **Las covariables futuras deterministas son decisivas en demanda con calendario:** el MLP sin calendario futuro empeoró incluso frente al GLM (MAE = 73.71, subiendo a 96.30 en marzo de 2026); incorporar el calendario paso a paso en el decodificador GRU redujo el MAE a 51.41.
* **La predicción directa multi-horizonte evita el sesgo de exposición:** DeepAR compitió a la par con la GRU en los días 1–7, pero la retroalimentación autorregresiva degradó su error en los días 15–30.
* **Más parámetros no equivalen a mejor generalización:** tanto en GRU como en DeepAR, una sola capa recurrente con regularización moderada venció a arquitecturas más profundas y pesadas.
* **Evaluar en pesos cambia la elección operativa:** optimizar solo la mediana (`P50`) subestima el riesgo asimétrico; acoplar pronósticos probabilísticos a una función de costos real demuestra por qué `P90` minimiza el costo total de operación.
