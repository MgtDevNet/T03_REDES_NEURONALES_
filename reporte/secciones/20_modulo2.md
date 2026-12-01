# Módulo 2: clasificación de conducción distractiva {#sec-m2}

La empresa quiere instalar cámaras en sus vehículos para detectar cuándo un conductor maneja distraído y emitir una alerta. Una alerta que no se dispara deja pasar un riesgo; una que se dispara sin motivo hace que los conductores dejen de prestarle atención. Este capítulo resume el trabajo del módulo; el código, los resultados y el informe original están en `modulo2_conduccion/`.

> **Pendiente (módulo 2):** el enunciado pide entrenar la configuración final de cada red con **al menos 30 semillas**; los resultados publicados tienen **10** (`results/final_*.json`, campo `semillas`). Además, `configs/cnn.yaml` no coincide con lo que se ejecutó (dice 25 y 20 configuraciones, 40 y 15 épocas, entrada de 160 px, paciencia 6 y 30 semillas; las corridas usaron 10 y 8 configuraciones, 20 y 8 épocas, 128 px, paciencia 4 y 10 semillas). Hay que subir la configuración usada para que el repositorio reproduzca las cifras de este capítulo.

## Datos {#sec-m2-datos}

### Fuente y construcción del conjunto {#sec-m2-fuente}

Se usa el *Multi-Class Driver Behavior Image Dataset* [@afridi2024], descrito por sus autores en *Data in Brief* [@afridi2025]. Según el artículo, las fotos se tomaron en Dhaka (Bangladesh), en buses públicos y vehículos particulares, con dos cámaras de teléfono, desde distintos ángulos y con distintas condiciones de luz; participaron 178 conductores durante 30 días y la anotación fue manual en cinco carpetas: conducción segura (`safe_driving`), giro (`turning`), escribir en el teléfono (`texting_phone`), hablar por teléfono (`talking_phone`) y otras actividades (`other_activities`: beber, voltearse hacia atrás, somnolencia).

**Aumento antes de publicar.** Los autores indican que guardaron las imágenes aumentadas **junto a las originales y con la misma etiqueta**, mediante rotación, espejo horizontal, zoom, cambios de brillo y recorte [@afridi2025]. El archivo publicado no dice qué archivo proviene de qué foto, así que una partición al azar podría poner una foto en entrenamiento y su versión girada en prueba. Por eso la partición se construyó después de auditar la similitud visual (@sec-m2-particion).

### Número de imágenes por clase y resolución {#sec-m2-inventario}

El ZIP de Mendeley Data contiene 7286 archivos de imagen. Diez JPEG no se pudieron decodificar (seis de `other_activities` y cuatro de `turning`) y se excluyeron. De las 7276 imágenes legibles, 6629 (91,1 %) miden 640 × 480 píxeles, 183 miden 683 × 384 y 182 miden 3072 × 4096; el ancho va de 576 a 4096 píxeles y el alto de 384 a 4160. El artículo menciona 400 × 600 píxeles; prevalece el inventario del ZIP, que es el que pide el enunciado. La @tbl-m2-inventario resume las clases.

Tabla: Imágenes por clase y luminancia media por imagen {#tbl-m2-inventario}

| Clase | Archivos publicados | Imágenes legibles | % de las legibles | Luminancia P10 / P50 / P90 |
|---|---:|---:|---:|---:|
| Conducción segura | 1679 | 1679 | 23,1 | 81,7 / 91,2 / 107,5 |
| Giro | 1343 | 1339 | 18,4 | 81,9 / 92,5 / 112,6 |
| Escribir en el teléfono | 1561 | 1561 | 21,5 | 79,8 / 91,1 / 104,1 |
| Hablar por teléfono | 1513 | 1513 | 20,8 | 80,2 / 91,5 / 104,9 |
| Otras actividades | 1190 | 1184 | 16,3 | 82,4 / 95,8 / 119,0 |

Nota. La luminancia es la media de intensidad en escala de grises (0 a 255) de cada imagen; P10, P50 y P90 son sus percentiles. Elaboración propia con datos de @afridi2024 (`modulo2_conduccion/results/inventario.json`).

## Caso de uso (tarea 1) {#sec-m2-caso-uso}

- **Quién recibe la alerta y cuándo.** El conductor, en la cabina, mientras el vehículo está en movimiento. El sistema examina cinco imágenes por segundo y, como hipótesis de diseño para un piloto, emite un sonido breve si detecta distracción en al menos tres de las cinco observaciones más recientes.
- **Qué acción desencadena.** El conductor corrige (suelta el teléfono, vuelve a mirar la vía). Si la distracción persiste o se repite en el mismo recorrido, se registra un evento para que el centro de operaciones lo revise y contacte al conductor cuando sea seguro. El sistema no acciona frenos ni dirección, y un giro normal no dispara la alerta por sí solo.
- **Restricciones del vehículo.** Cámara fija orientada al rostro, las manos y el volante, con campo de visión que alcance el regazo, soporte contra vibraciones y funcionamiento con contraluz y de noche. El cómputo es local, en un equipo embebido, para que la alerta funcione sin cobertura celular. El presupuesto inicial es de 200 ms por imagen en el percentil 95 (captura, preprocesamiento e inferencia), de modo que la decisión llegue en alrededor de un segundo. Una cámara tapada o un rostro fuera de cuadro generan un estado de «no disponible» separado de la alerta.
- **Datos que se guardan.** Para la revisión operativa bastan hora, vehículo y tipo de evento; conservar imágenes exigiría una política de acceso y retención.

El modelo final cumple con holgura el presupuesto de latencia en un procesador de escritorio (12,1 ms en el percentil 95 con un hilo, @tbl-m2-comparacion), aunque falta medirlo en el equipo embebido de la flota.

## Análisis descriptivo (tarea 2) {#sec-m2-descriptivo}

### Balance de clases e iluminación {#sec-m2-balance}

La @fig-m2-distribucion muestra que las clases están razonablemente balanceadas: la más frecuente (conducción segura) tiene 1,42 veces el tamaño de la menor (otras actividades). La luminancia es parecida entre clases (medianas entre 91 y 96), pero «otras actividades» tiene la mayor dispersión (36,6 puntos entre P10 y P90) y más imágenes muy claras. Esa medida resume toda la imagen: una ventana brillante puede elevarla aunque la cara del conductor esté en sombra.

![Imágenes por clase y partición (arriba) y luminancia media por imagen (abajo)](modulo2_conduccion/figures/distribucion.png){#fig-m2-distribucion}

Nota. *train*, *val* y *test* son entrenamiento, validación y prueba. Elaboración propia con datos de @afridi2024.

### Ángulo, tipo de vehículo y duplicados {#sec-m2-angulo}

La @fig-m2-muestra presenta ejemplos de cada clase. Conviven encuadres laterales, que dejan ver ambas manos, con vistas oblicuas y más cerradas, en las que el volante o el marco de la puerta ocultan el regazo; hay cabinas amplias de bus y cabinas de automóvil con el volante cerca de la cámara; y hay contraluces con ventanas claras y rostros oscuros. Las mismas cabinas, volantes y fondos aparecen en clases distintas. El ZIP no trae variables de vehículo, ángulo, conductor ni sesión, así que estas observaciones son cualitativas. La presencia de duplicados y casi duplicados se cuantifica en la @sec-m2-particion.

![Ejemplos representativos de cada clase](modulo2_conduccion/figures/muestra_clases.jpg){#fig-m2-muestra}

Nota. Miniaturas compuestas a partir de imágenes de Afridi, Kafy, Moon y Shakil [-@afridi2024], con licencia CC BY 4.0.

### Hipótesis sobre las clases difíciles {#sec-m2-hipotesis}

1. **Giro y conducción segura** se pueden confundir cuando solo cambia la dirección de la mirada.
2. **Escribir en el teléfono y otras actividades** se pueden confundir cuando el objeto está oculto o el conductor mira hacia abajo.
3. **Hablar por teléfono** se puede confundir con cubrirse la boca o apoyar la mano en la cara.
4. **Otras actividades** reúne gestos muy distintos (beber, voltearse, somnolencia); su menor tamaño y su heterogeneidad deberían darle la menor sensibilidad.

Los resultados (@sec-m2-por-clase) confirman la cuarta y, en parte, la tercera, pero no la primera: el error dominante no fue confundir giro con conducción segura, sino confundir conducción segura con otras actividades.

## Partición sin fuga de información (tarea 3) {#sec-m2-particion}

**Método de verificación.** Primero se comparan los SHA-256 de los archivos (duplicados exactos). Para comparar contenido, cada imagen se lleva a escala de grises y se resume con un *hash* perceptual de 63 bits: los coeficientes de baja frecuencia de su transformada discreta del coseno. Cada imagen original se compara con hasta 20 vistas de cada una de las otras (espejo, giros de −15°, −7°, 7° y 15°, y un recorte central que imita el zoom), es decir, con las mismas transformaciones que los autores dicen haber usado. Dos imágenes se declaran casi iguales si la distancia de Hamming entre sus *hashes* es de 20 bits o menos **y** la correlación de sus píxeles centrales, ya normalizados, es de al menos 0,94. Normalizar quita el efecto de un cambio uniforme de brillo o contraste.

**Elección del umbral.** Una corrida exploratoria con 12 bits y correlación de 0,975 dejaba 354 pares candidatos entre particiones al revisarlos con un criterio más amplio, y otra con 18 bits y 0,95 dejaba 410. Al revisar a ojo 18 pares de cada una (elegidos con semilla 42) aparecieron fotogramas de la misma persona y la misma cabina con cambios pequeños de pose, así que se adoptó el criterio más amplio. Las similitudes son transitivas: si A se parece a B y B a C, las tres quedan en el mismo grupo.

**División.** Con semilla 42 se formaron diez pliegues estratificados por clase y agrupados por componente conexa (un grupo nunca se parte). Siete pliegues son de entrenamiento, uno de validación (hiperparámetros, parada temprana y umbral de alerta) y dos de prueba, lo que da aproximadamente 70 %, 10 % y 20 % con todas las clases en cada conjunto (@tbl-m2-particion). Todos los modelos del módulo usan este mismo manifiesto (`data/processed/particiones.csv`).

Tabla: Imágenes por clase en cada partición {#tbl-m2-particion}

| Clase | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Conducción segura | 1175 | 168 | 336 |
| Giro | 944 | 132 | 263 |
| Escribir en el teléfono | 1077 | 152 | 332 |
| Hablar por teléfono | 1064 | 147 | 302 |
| Otras actividades | 829 | 119 | 236 |
| **Total** | **5089** | **718** | **1469** |

Nota. Elaboración propia (`modulo2_conduccion/data/processed/particiones.csv`).

**Resultado de la auditoría.** La regla visual encontró 99 449 pares de imágenes casi iguales, 28 929 de ellos con etiquetas distintas (capturas de una misma cabina con gestos diferentes). Se formaron 890 grupos, 256 con más de una imagen; el mayor tuvo 631. Una segunda búsqueda exhaustiva, hecha **después** de asignar las particiones, encontró **cero** pares casi iguales entre particiones distintas, y la búsqueda por SHA-256 también dio cero. La garantía cubre las transformaciones y los umbrales descritos; como no hay identificadores de conductor ni de sesión, pueden quedar dependencias que la regla visual no detecta (por ejemplo, el mismo conductor en otra pose y con otra ropa). Dentro de una misma partición sí quedan casi duplicados: en la @fig-m2-bien, los dos aciertos de conducción segura son prácticamente la misma foto.

## Modelo de referencia (tarea 4) {#sec-m2-referencia}

Se usa MobileNetV3-Small [@howard2019] con los pesos `IMAGENET1K_V1` de Torchvision, preentrenada en ImageNet [@deng2009], **congelada** y en modo de evaluación. Se le quita el clasificador y se conservan las 576 características que salen del promedio global (*global average pooling*). Cada imagen se convierte a RGB, se redimensiona su lado corto a 256 píxeles, se recorta el centro a 224 × 224 y se normaliza con la media y la desviación de ImageNet, sin aumento de datos.

Sobre esas características se ajusta `StandardScaler → LogisticRegression` multinomial con penalización L2 (@sec-m2-fund-softmax). Se probaron $C \in \{0{,}01;\ 0{,}1;\ 1\}$ (inverso de la fuerza de la penalización) y se eligió **$C = 0{,}01$** por F1 macro en validación (0,652). En prueba, la exactitud fue de **66,1 %** y el F1 macro de **0,674**. La debilidad principal es «otras actividades»: precisión de 32,5 %, porque recibe muchas imágenes de conducción segura (143 casos, @fig-m2-confusion-ref). El modelo tiene 2885 parámetros entrenables y todo el experimento tomó 163,5 s en CPU. Las 30 repeticiones con semillas distintas dieron exactamente el mismo F1 (desviación 0), porque L-BFGS es determinista en este problema convexo.

![Matriz de confusión del modelo de referencia en prueba](modulo2_conduccion/figures/baseline_confusion.png){#fig-m2-confusion-ref}

Nota. Regresión logística multinomial sobre características de MobileNetV3-Small congelada. Elaboración propia.

## Redes neuronales (tarea 5) {#sec-m2-redes}

### Red convolucional propia {#sec-m2-scratch}

Es una VGG compacta: `depth` bloques, cada uno con dos convoluciones 3 × 3 seguidas de normalización por lotes [@ioffe2015] y ReLU, y un *max-pooling* 2 × 2 que reduce a la mitad el alto y el ancho. El número de filtros empieza en `width` y se duplica en cada bloque. Al final, un promedio global, *dropout* [@srivastava2014] y una capa lineal producen los cinco *logits*. La búsqueda eligió 4 bloques y 16 filtros iniciales (16 → 32 → 64 → 128) con entrada de 128 × 128, lo que da **294 645 parámetros entrenables** (@fig-m2-arq-scratch).

![Arquitectura de la red convolucional propia](modulo2_conduccion/figures/scratch_arquitectura.png){#fig-m2-arq-scratch}

Nota. Detalle capa por capa en `modulo2_conduccion/results/scratch_arquitectura.txt`. Elaboración propia.

### Ajuste fino de MobileNetV3-Small {#sec-m2-transfer}

Se parte de MobileNetV3-Small preentrenada en ImageNet [@howard2019; @deng2009] y se reemplaza su última capa por una de 5 salidas. A diferencia del modelo de referencia, aquí **se entrenan todos los pesos**, pero con tasas de aprendizaje distintas: la cabeza nueva aprende con la tasa $\eta$ y el cuerpo preentrenado con $\eta \times m$, donde $m$ (`backbone_mult`) se buscó entre 0,01 y 1 (@sec-m2-fund-ajuste). La búsqueda eligió $m \approx 0{,}098$: el cuerpo aprende unas diez veces más lento, para ajustar los rasgos de ImageNet sin destruirlos. La red tiene **1 522 981 parámetros entrenables** y pesa 5,9 MB (@fig-m2-arq-transfer). Se eligió una arquitectura liviana porque la app se publica en un servidor gratuito con poca memoria y porque el caso de uso exige cómputo embebido.

![Arquitectura de la red con ajuste fino](modulo2_conduccion/figures/transfer_arquitectura.png){#fig-m2-arq-transfer}

Nota. Detalle capa por capa en `modulo2_conduccion/results/transfer_arquitectura.txt`. Elaboración propia con la arquitectura de @howard2019.

> **Pendiente (módulo 2):** el enunciado pide que el diagrama de arquitectura muestre las dimensiones de entrada y salida de cada capa y sus funciones de activación. Las @fig-m2-arq-scratch y @fig-m2-arq-transfer muestran bloques sin dimensiones intermedias (por ejemplo, 128×128×3 → 64×64×16 → … → 8×8×128 → 128 → 5).

### Aumento de datos y regularización {#sec-m2-aumento}

Ambas redes usan el mismo aumento **en línea** (se aplica al azar en cada época, solo en entrenamiento), en dos intensidades que la búsqueda trató como hiperparámetro (@tbl-m2-aumento). Las dos redes finales eligieron la intensidad fuerte. El espejo horizontal es coherente con el conjunto: los autores ya publicaron versiones espejadas. Validación y prueba solo se redimensionan, se recortan al centro y se normalizan.

Tabla: Transformaciones de aumento de datos {#tbl-m2-aumento}

| Transformación | Suave | Fuerte |
|---|---|---|
| Recorte aleatorio redimensionado (fracción del área, proporción) | 0,8–1; 0,8–1,25 | 0,6–1; 0,8–1,25 |
| Espejo horizontal | probabilidad 0,5 | probabilidad 0,5 |
| Rotación | ±7° | ±15° |
| Brillo, contraste, saturación, tono | 0,2; 0,2; 0,1; — | 0,4; 0,4; 0,3; 0,05 |
| Borrado aleatorio de un rectángulo | — | probabilidad 0,25; 2 %–12 % del área |

Nota. Elaboración propia (`modulo2_conduccion/src/train_cnn.py`, función `make_transforms`).

Además del aumento, la búsqueda ajustó cuatro regularizaciones: *dropout* antes de la última capa, decaimiento de pesos desacoplado de AdamW [@loshchilov2019], suavizado de etiquetas [@szegedy2016] y, opcionalmente, pesos por clase en la pérdida. A eso se suman la parada temprana por F1 macro en validación (se guarda la mejor época) y una tasa de aprendizaje con calentamiento lineal durante la primera época y decaimiento coseno después.

### Búsqueda de hiperparámetros {#sec-m2-busqueda}

Se usó Optuna [@akiba2019] con el muestreador TPE [@bergstra2011], que, después de unas configuraciones al azar, propone nuevas en las regiones donde el F1 de validación fue mejor, y con poda por mediana, que detiene una configuración que va peor que la mediana de las anteriores en la misma época. El espacio incluyó la tasa de aprendizaje, el decaimiento de pesos, el optimizador (AdamW o SGD con momento de Nesterov), el *dropout*, la intensidad del aumento, el suavizado de etiquetas y los pesos por clase; para la red propia, además, el ancho y la profundidad, y para el ajuste fino, la arquitectura (MobileNetV3 pequeña o grande, EfficientNet-B0, ResNet-18) y el multiplicador $m$. La @tbl-m2-busqueda resume el presupuesto de cada familia y la configuración elegida.

Tabla: Presupuesto de búsqueda y resultado de cada familia de modelos {#tbl-m2-busqueda}

| Modelo | Configuraciones (completas / podadas) | Tiempo de búsqueda | Mejor F1 macro en validación | Configuración elegida |
|---|---:|---:|---:|---|
| Regresión logística | 3 / 0 | 164 s (con extracción) | 0,652 | $C = 0{,}01$ |
| CNN propia | 10 (7 / 3) | 2406 s | 0,648 | AdamW, $\eta = 1{,}1 \times 10^{-3}$, 4 bloques de ancho 16, aumento fuerte, *dropout* 0,08, suavizado 0,14 |
| Ajuste fino | 8 (7 / 1) | 2585 s | 0,719 | MobileNetV3-Small, AdamW, $\eta = 2{,}9 \times 10^{-4}$, $m = 0{,}098$, aumento fuerte, *dropout* 0,03, suavizado 0,12 |

Nota. Tiempos en GPU de Google Colab para las redes y en CPU para la regresión. Elaboración propia (`modulo2_conduccion/results/busqueda_*.csv` y `mejor_*.json`).

La @fig-m2-optuna-scratch y la @fig-m2-optuna-transfer muestran el F1 de validación de cada configuración. Dos observaciones importan para interpretar la búsqueda:

- **En la práctica fue una búsqueda aleatoria.** TPE empieza a modelar después de `startup_trials = 8` configuraciones al azar. El ajuste fino tuvo exactamente 8, así que ninguna la propuso TPE; la red propia tuvo solo 2 propuestas por TPE.
- **SGD fracasó siempre.** Las 10 configuraciones con SGD (5 por familia) quedaron por debajo de 0,43 en F1, y varias cerca de 0,16, que es lo que se obtiene prediciendo casi siempre una clase. Con tan pocas configuraciones, el resultado dice que SGD necesita tasas más altas que las del rango explorado, no que AdamW sea mejor en general.

![Historia de la búsqueda de hiperparámetros de la CNN propia](modulo2_conduccion/figures/optuna_historia_scratch.png){#fig-m2-optuna-scratch}

Nota. Cada punto es una configuración (*trial*); la línea es el mejor F1 macro de validación hasta ese momento. Elaboración propia con Optuna [@akiba2019].

![Historia de la búsqueda de hiperparámetros del ajuste fino](modulo2_conduccion/figures/optuna_historia_transfer.png){#fig-m2-optuna-transfer}

Nota. Igual que la @fig-m2-optuna-scratch, para el ajuste fino. Elaboración propia con Optuna [@akiba2019].

### Curvas de aprendizaje {#sec-m2-curvas}

La @fig-m2-curvas-scratch muestra que la red propia aprende de forma ruidosa: la pérdida de validación salta de una época a otra y el F1 de validación seguía subiendo en la época 20, el máximo permitido, en varias semillas. La parada temprana (paciencia de 4 épocas) actuó en 5 de las 10 semillas. El modelo guardado (semilla 2) tuvo su mejor época en la 17.

La @fig-m2-curvas-transfer muestra el ajuste fino: converge en unas 5 épocas y después la pérdida de validación se aplana mientras la de entrenamiento sigue bajando un poco. Con un máximo de 8 épocas, la parada temprana **no llegó a actuar** en ninguna semilla; lo que sí actuó fue la restauración de la mejor época (la 5 en el modelo guardado).

![Curvas de aprendizaje de la CNN propia](modulo2_conduccion/figures/scratch_curvas_aprendizaje.png){#fig-m2-curvas-scratch}

Nota. Izquierda: entropía cruzada por época (línea gruesa: semilla guardada; líneas finas: las demás). Derecha: F1 macro de validación de las 10 semillas. Elaboración propia.

![Curvas de aprendizaje del ajuste fino](modulo2_conduccion/figures/transfer_curvas_aprendizaje.png){#fig-m2-curvas-transfer}

Nota. Igual que la @fig-m2-curvas-scratch, para el ajuste fino. Elaboración propia.

> **Pendiente (módulo 2):** el enunciado pide señalar en las curvas dónde actuó la parada temprana (por ejemplo, con una línea vertical en la mejor época). Con el presupuesto de épocas usado, la red propia quedó probablemente subentrenada; si se repiten las corridas con 30 semillas, conviene volver a las 40 épocas que fija `cnn.yaml`.

## Evaluación (tarea 6) {#sec-m2-evaluacion}

### Comparación de los modelos {#sec-m2-comparacion}

La @tbl-m2-comparacion reúne la regla de comparación justa: mismas particiones, presupuesto de búsqueda, variación entre semillas y complejidad. El ajuste fino es el mejor modelo por F1 macro de validación y también en prueba. La CNN propia, en cambio, **no supera** al modelo de referencia: su mediana está por debajo de la regresión logística y su variación entre semillas es diez veces mayor.

Tabla: Comparación de los tres modelos del módulo 2 {#tbl-m2-comparacion}

| Modelo | F1 macro en validación (media) | F1 macro en prueba, modelo guardado | Exactitud en prueba, modelo guardado | F1 en prueba entre semillas: media ± desv. (mín.–máx.) | Parámetros entrenables | Latencia p95 en CPU | Tamaño |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regresión logística | 0,652 | 0,674 | 66,1 % | 0,674 ± 0 (30 semillas) | 2885 | — | — |
| CNN propia | 0,622 | 0,647 | 64,1 % | 0,626 ± 0,139 (0,235–0,720) | 294 645 | 18,1 ms | 1,1 MB |
| **Ajuste fino** | **0,715** | **0,760** | **76,1 %** | **0,745 ± 0,013 (0,716–0,761)** | 1 522 981 | 12,1 ms | 5,9 MB |

Nota. Las redes tienen 10 semillas. La latencia se midió con un hilo de CPU. En la regresión, la MobileNetV3 que extrae las características está congelada y no suma parámetros entrenables. Elaboración propia (`modulo2_conduccion/results/comparacion_modelos.csv` y `final_*.json`).

### Variación entre semillas {#sec-m2-semillas}

La @fig-m2-semillas muestra el F1 macro en prueba de cada semilla. En el ajuste fino todas las semillas superan al modelo de referencia (la peor, 0,716, contra 0,674). En la red propia, nueve semillas quedan entre 0,633 y 0,720, alrededor del modelo de referencia, y una (la semilla 5) **colapsó**: su mejor época fue la primera, se detuvo en la quinta y terminó con F1 de 0,235, cerca de lo que se obtendría prediciendo casi siempre una sola clase. Ese colapso explica casi toda la desviación de 0,139; sin él, la desviación sería de 0,025. Que entrenar desde cero falle con algunas semillas es, en sí, un resultado: la red propia es menos confiable que partir de pesos preentrenados.

![F1 macro en prueba de cada semilla, por modelo](modulo2_conduccion/figures/semillas_boxplot.png){#fig-m2-semillas}

Nota. La línea punteada es el modelo de referencia (0,674). Elaboración propia (`modulo2_conduccion/results/*_semillas.csv`).

### Métricas por clase y matriz de confusión {#sec-m2-por-clase}

La @tbl-m2-por-clase y la @fig-m2-confusion presentan el modelo guardado del ajuste fino (semilla 0). Las clases de teléfono y el giro superan 0,85 de F1. Las dos débiles son conducción segura (sensibilidad de 66 %) y otras actividades (precisión de 44 %), y el motivo es el mismo: 108 de las 336 imágenes de conducción segura se clasifican como otras actividades. La red reduce esa confusión frente al modelo de referencia (143 casos) pero no la elimina.

Tabla: Precisión, sensibilidad y F1 por clase del ajuste fino en prueba {#tbl-m2-por-clase}

| Clase | Precisión | Sensibilidad | F1 | Imágenes |
|---|---:|---:|---:|---:|
| Conducción segura | 75,3 % | 66,4 % | 0,706 | 336 |
| Giro | 87,0 % | 86,3 % | 0,866 | 263 |
| Escribir en el teléfono | 89,0 % | 83,1 % | 0,860 | 332 |
| Hablar por teléfono | 89,9 % | 82,8 % | 0,862 | 302 |
| Otras actividades | 43,8 % | 60,2 % | 0,507 | 236 |
| **Promedio macro** | **77,0 %** | **75,8 %** | **0,760** | 1469 |

Nota. Elaboración propia (`modulo2_conduccion/results/transfer_metricas.json`).

![Matriz de confusión del ajuste fino en prueba](modulo2_conduccion/figures/transfer_confusion.png){#fig-m2-confusion}

Nota. Filas: clase real; columnas: clase predicha. Modelo guardado (semilla 0). Elaboración propia.

### Aciertos y errores {#sec-m2-ejemplos}

La @fig-m2-bien muestra diez aciertos y la @fig-m2-mal diez errores del ajuste fino (dos por clase real), cada uno con su mapa Grad-CAM superpuesto (@sec-m2-interpretabilidad). Algunos patrones se ven directamente en las figuras:

- **Aciertos:** el mapa cae sobre lo que define la clase: el teléfono en la mano al escribir, la oreja y el teléfono al hablar, el brazo sobre el volante al girar, la mano en la cara en otras actividades.
- **Siete de los diez errores terminan en «otras actividades»,** la clase cajón de sastre: una mano cerca de la cara o del pecho basta para que la red elija esa clase aunque la etiqueta sea conducción segura o giro.
- **Etiquetas discutibles:** en el primer error, etiquetado como conducción segura, el conductor tiene un dedo sobre los labios, un gesto que encaja en otras actividades.
- **Fondo:** en los dos errores de otras actividades (que en realidad son casi la misma foto) el mapa resalta una franja del tablero además de la mano en la cara; la red pudo apoyarse en un rasgo de la cabina.

![Diez imágenes bien clasificadas por el ajuste fino, con su mapa Grad-CAM](modulo2_conduccion/figures/transfer_bien_gradcam.png){#fig-m2-bien}

Nota. Título de cada imagen: clase real, clase predicha y probabilidad. Rojo: regiones que más aumentan la puntuación de la clase predicha. Elaboración propia con imágenes de @afridi2024 (CC BY 4.0).

![Diez imágenes mal clasificadas por el ajuste fino, con su mapa Grad-CAM](modulo2_conduccion/figures/transfer_mal_gradcam.png){#fig-m2-mal}

Nota. Igual que la @fig-m2-bien. Elaboración propia con imágenes de @afridi2024 (CC BY 4.0).

> **Pendiente (módulo 2):** el enunciado pide **explicar los errores**. La columna `explicacion` de `results/transfer_mal_clasificadas.csv` y `transfer_bien_clasificadas.csv` está vacía. Falta una explicación por imagen (qué hace el conductor, por qué la red pudo confundirse, si la etiqueta es discutible) que confirme o corrija las observaciones de arriba.

## Interpretabilidad (tarea 7) {#sec-m2-interpretabilidad}

Se usa Grad-CAM [@selvaraju2017] sobre la última capa convolucional (`features.12` en MobileNetV3-Small): pondera cada mapa de activación por el promedio de su gradiente respecto a la clase y se queda con la parte positiva (@sec-m2-fund-gradcam). Se eligió porque no requiere modificar ni reentrenar la red, funciona con cualquier CNN y produce un mapa del tamaño de la imagen.

**¿El mapa depende de lo que aprendió la red?** Un mapa de saliencia puede parecer razonable aunque no tenga relación con el modelo [@adebayo2018]. Como prueba de cordura se compararon, en 20 imágenes, los mapas del modelo entrenado con los de la misma arquitectura con pesos aleatorios: la correlación fue de −0,14 en el ajuste fino y de 0,22 en la red propia. Correlaciones bajas indican que los mapas sí cambian cuando cambian los pesos, es decir, que reflejan lo aprendido.

**¿Mira al conductor o al fondo?** En los aciertos (@fig-m2-bien) mira sobre todo al conductor: manos, teléfono, cara y brazo sobre el volante. En los errores (@fig-m2-mal) aparecen también regiones del vehículo, como la franja del tablero. El mapa promedio por clase (@fig-m2-gradcam-promedio) muestra zonas distintas para cada clase (centro-derecha, donde suelen estar las manos y el teléfono, para escribir; una franja vertical para giro), pero hay que leerlo con cautela: como el encuadre cambia de una foto a otra, la misma posición en la imagen no corresponde a la misma parte del cuerpo.

![Mapa Grad-CAM promedio de 40 imágenes de prueba por clase predicha](modulo2_conduccion/figures/transfer_gradcam_promedio.png){#fig-m2-gradcam-promedio}

Nota. Promedio de los mapas normalizados del ajuste fino; amarillo: mayor importancia. Elaboración propia.

## Preguntas de negocio {#sec-m2-negocio}

### Política de alertas {#sec-m2-alertas}

**Agrupación.** *Sin alerta*: conducción segura y giro. Girar es parte normal de la conducción: el conductor mira a los lados porque la maniobra lo exige, y alertar ahí generaría falsas alarmas constantes que llevarían a ignorar el sistema. *Con alerta*: escribir y hablar por teléfono y otras actividades, porque quitan la vista, las manos o la atención de la vía.

**Puntaje y umbral.** El puntaje de alerta es la suma de las probabilidades de las tres clases con alerta; se alerta si supera un umbral $u$. Para elegir $u$ se asignó un costo relativo de 3 a una distracción no detectada y de 1 a una falsa alarma, y se eligió el umbral que minimiza $3 \times \text{no detectadas} + 1 \times \text{falsas alarmas}$ **en validación**. El resultado, $u = 0{,}41$, se evalúa después en prueba (@tbl-m2-umbrales y @fig-m2-umbral). Con ese umbral, por cada 1000 imágenes habría 153,8 falsas alarmas y 24,5 distracciones no detectadas; la alerta detecta el 95,9 % de las distracciones y el 78,7 % de las alertas son correctas. Subir el umbral a 0,5 reduce las falsas alarmas a 97 por mil, pero duplica las distracciones no detectadas (53 por mil).

Tabla: Falsas alarmas y distracciones no detectadas por cada 1000 imágenes de prueba según el umbral {#tbl-m2-umbrales}

| Umbral | Falsas alarmas por 1000 | No detectadas por 1000 | Sensibilidad de la alerta | Precisión de la alerta |
|---:|---:|---:|---:|---:|
| 0,10 | 347,2 | 0,7 | 99,9 % | 63,0 % |
| 0,20 | 273,7 | 3,4 | 99,4 % | 68,3 % |
| 0,30 | 217,8 | 7,5 | 98,7 % | 72,9 % |
| **0,41** | **153,8** | **24,5** | **95,9 %** | **78,7 %** |
| 0,50 | 97,3 | 53,1 | 91,0 % | 84,7 % |
| 0,60 | 66,0 | 93,9 | 84,1 % | 88,3 % |
| 0,70 | 38,1 | 143,0 | 75,9 % | 92,2 % |
| 0,80 | 20,4 | 198,1 | 66,6 % | 95,1 % |
| 0,90 | 4,8 | 264,1 | 55,4 % | 98,6 % |

Nota. Ajuste fino, 1469 imágenes de prueba. En negrilla, el umbral elegido en validación con costo 3:1. Tabla completa en `modulo2_conduccion/results/umbrales.csv`. Elaboración propia.

![Falsas alarmas y distracciones no detectadas según el umbral de alerta](modulo2_conduccion/figures/transfer_umbral_alertas.png){#fig-m2-umbral}

Nota. Ajuste fino en prueba. La línea vertical marca el umbral elegido en validación (0,41). Elaboración propia.

Dos advertencias. Primero, las cifras son **por imagen**: el caso de uso alerta con tres de cinco imágenes consecutivas, lo que debería reducir las falsas alarmas aisladas, pero eso no se evaluó porque el conjunto no tiene secuencias. Segundo, 154 falsas alarmas por mil imágenes son muchas para un uso real: la mayoría vienen de conducción segura confundida con otras actividades (@sec-m2-por-clase), así que mejorar esa clase es lo que más reduciría la fatiga de alertas.

> **Pendiente (módulo 2):** justificar el costo relativo 3:1 (por qué una distracción no detectada cuesta tres falsas alarmas) o mostrar cómo cambia el umbral con otros costos (por ejemplo, 2:1 y 5:1).

### Generalización a una flota colombiana {#sec-m2-generalizacion}

> **Pendiente (módulo 2):** formular hipótesis sobre cómo cambiaría el desempeño en una flota colombiana (cámara fija en lugar de celular, cabinas de buses distintos, conductores y vestimenta distintos, iluminación y clima, posición del volante) y proponer cómo validarlo antes de implementarlo (por ejemplo, un piloto con imágenes etiquetadas de la propia flota y particiones por conductor).

### Medidas preventivas {#sec-m2-preventivas}

> **Pendiente (módulo 2):** con base en las clases más frecuentes y los errores del modelo, recomendar medidas preventivas además de la alerta (por ejemplo, soportes de teléfono, políticas sobre el uso del celular en ruta, capacitación, pausas contra la fatiga).

## Discusión {#sec-m2-discusion}

### ¿Qué aportó la red frente al modelo de referencia? {#sec-m2-aporte}

- **Métricas.** El ajuste fino mejora el F1 macro en prueba de 0,674 a 0,745 en promedio entre semillas (0,760 el modelo guardado), y la mejora se concentra en conducción segura y otras actividades, las clases que más pesan en las falsas alarmas. La CNN propia no aporta: queda en el nivel del modelo de referencia.
- **Variabilidad.** Las diez semillas del ajuste fino quedan por encima del modelo de referencia, con una desviación de 0,013. La CNN propia es inestable (una semilla colapsó).
- **Costo de cómputo.** La regresión se ajusta en menos de 3 minutos en CPU; cada red requirió unos 40 minutos de búsqueda y unos 65 de semillas en GPU. En inferencia, la red final es rápida (12 ms) y liviana (5,9 MB).
- **Comparación justa, con salvedades.** Todos los modelos usan las mismas particiones, pero la red propia trabaja con imágenes de 128 píxeles y las otras dos con 224, y las redes tuvieron 8 y 10 configuraciones frente a 3 de la regresión. Ninguna de las dos diferencias cambia la conclusión: el ajuste fino supera al modelo de referencia en todas sus semillas.
- **Interpretabilidad.** La regresión sobre características congeladas no ofrece un mapa por imagen; la red, con Grad-CAM, permite revisar en qué se apoya cada alerta.
- **Negocio.** Con la red, la política de alertas detecta el 95,9 % de las distracciones con 154 falsas alarmas por mil imágenes.

> **Pendiente (módulo 2):** listado de aprendizajes del proceso de modelamiento (por ejemplo, la cadena de pares débiles que unió 6624 imágenes en un solo grupo, @sec-m2-caceria; el fracaso sistemático de SGD; la inestabilidad de entrenar desde cero; la confusión de conducción segura con otras actividades).

## Fundamentación matemática del módulo {#sec-m2-fundamentacion}

### Convolución, *pooling* y normalización por lotes {#sec-m2-fund-conv}

**Convolución.** Una capa convolucional con $C_{\text{in}}$ canales de entrada y $C_{\text{out}}$ filtros de tamaño $k \times k$ calcula, para cada filtro $o$ y cada posición $(i, j)$,
$$y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}} \sum_{p=0}^{k-1} \sum_{q=0}^{k-1} W_{o,c,p,q}\; x_{c,\, i+p,\, j+q}.$$
El mismo filtro recorre toda la imagen (pesos compartidos), por lo que la capa tiene $C_{\text{out}} (C_{\text{in}} k^2 + 1)$ parámetros sin importar el tamaño de la imagen. En la red propia, $k = 3$ con relleno de 1 píxel, así que el alto y el ancho no cambian.

**Max-pooling.** Con ventana y paso 2, $y_{c,i,j} = \max_{p,q \in \{0,1\}} x_{c,\, 2i+p,\, 2j+q}$: reduce el alto y el ancho a la mitad y da algo de tolerancia a desplazamientos pequeños. El **promedio global** final, $y_c = \frac{1}{HW} \sum_{i,j} x_{c,i,j}$, convierte cada mapa en un número.

**Normalización por lotes** [@ioffe2015]. Para cada canal, con la media $\mu_B$ y la varianza $\sigma_B^2$ del lote,
$$\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta,$$
donde $\gamma$ y $\beta$ se aprenden. En evaluación se usan promedios móviles de $\mu$ y $\sigma^2$ acumulados durante el entrenamiento, de modo que la predicción de una imagen no depende de las demás.

### *Softmax* y entropía cruzada {#sec-m2-fund-softmax}

La última capa produce un *logit* $z_k$ por clase. *Softmax* los convierte en probabilidades:
$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K = 5.$$
Si la etiqueta de la imagen $n$ se modela como una variable categórica (multinomial con un ensayo) con probabilidades $p_{n,1}, \dots, p_{n,K}$ y se codifica como $y_{n,k} \in \{0, 1\}$, la verosimilitud de $N$ imágenes independientes es
$$L(\theta) = \prod_{n=1}^{N} \prod_{k=1}^{K} p_{n,k}^{\,y_{n,k}}.$$
Maximizarla equivale a minimizar el logaritmo negativo promedio, que es la **entropía cruzada**:
$$\mathcal L(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{K} y_{n,k} \log p_{n,k}.$$
Su gradiente respecto a los *logits* es simplemente $\partial \mathcal L_n / \partial z_{n,k} = p_{n,k} - y_{n,k}$, el punto de partida de la retropropagación. La regresión logística del modelo de referencia usa la misma pérdida con $z_k = \mathbf w_k^\top \mathbf x + b_k$ y le suma la penalización $\frac{1}{2C} \sum_k \lVert \mathbf w_k \rVert^2$.

**Suavizado de etiquetas** [@szegedy2016]. Con parámetro $\varepsilon$, se reemplaza el objetivo $y_{n,k}$ por $(1 - \varepsilon)\, y_{n,k} + \varepsilon / K$. Así la red no puede reducir la pérdida empujando una probabilidad hasta 1, lo que la vuelve menos confiada en exceso. **Pesos por clase:** si se activan, el término de la clase $k$ se multiplica por $w_k = N / (K N_k)$, con $N_k$ las imágenes de esa clase en entrenamiento.

### Ajuste fino y tasa de aprendizaje {#sec-m2-fund-ajuste}

Sean $\theta_B$ los pesos del cuerpo preentrenado y $\theta_H$ los de la cabeza nueva. El ajuste fino inicializa $\theta_B$ con los pesos de ImageNet y $\theta_H$ al azar, y minimiza la entropía cruzada sobre ambos con tasas distintas:
$$\theta_H \leftarrow \theta_H - \eta_t\, \Delta_H, \qquad \theta_B \leftarrow \theta_B - m\, \eta_t\, \Delta_B, \qquad 0 < m \le 1,$$
donde $\Delta$ es el paso que calcula AdamW (@sec-fund-comun) y $m$ es el multiplicador del cuerpo. Con $m = 0$ se recuperaría el modelo de referencia (cuerpo congelado); con $m = 1$, todo aprendería al mismo ritmo. La tasa sigue un calentamiento lineal durante los $S_w$ pasos de la primera época y un decaimiento coseno hasta cero en los $S$ pasos totales:
$$\eta_t = \eta \cdot \begin{cases} (t+1)/S_w & t < S_w, \\ \tfrac{1}{2}\left[1 + \cos\!\left(\pi\, \frac{t - S_w}{S - S_w}\right)\right] & t \ge S_w. \end{cases}$$

### Transformaciones de aumento {#sec-m2-fund-aumento}

Cada transformación de la @tbl-m2-aumento es una función aleatoria $T$ sobre la imagen $x$, con coordenadas de píxel $(u, v)$ relativas al centro:

- **Espejo horizontal:** $x'(u, v) = x(-u, v)$, con probabilidad 0,5.
- **Rotación** por un ángulo $\alpha \sim \mathcal U(-\alpha_{\max}, \alpha_{\max})$: $x'(\mathbf r) = x(R_{-\alpha} \mathbf r)$, con $R_\alpha = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}$.
- **Recorte aleatorio redimensionado:** se elige un rectángulo con área $s \cdot A$, $s \sim \mathcal U(s_{\min}, 1)$, y proporción $r$ con $\log r \sim \mathcal U(\log 0{,}8, \log 1{,}25)$; se recorta y se reescala al tamaño de entrada, lo que imita acercamientos y encuadres distintos.
- **Brillo, contraste y saturación** con factores $b, c, s \sim \mathcal U(1 - \delta, 1 + \delta)$: $x' = b\,x$ (brillo); $x' = c\,x + (1 - c)\,\bar x$, con $\bar x$ la media en gris (contraste); y la misma mezcla con la versión en grises de la imagen (saturación).
- **Borrado aleatorio:** se reemplaza un rectángulo de 2 % a 12 % del área por valores aleatorios, con probabilidad 0,25, lo que obliga a la red a no depender de una sola región.

### Métricas {#sec-m2-fund-metricas}

Con $VP_k$, $FP_k$ y $FN_k$ los verdaderos positivos, falsos positivos y falsos negativos de la clase $k$ en la matriz de confusión:
$$\text{Precisión}_k = \frac{VP_k}{VP_k + FP_k}, \qquad \text{Sensibilidad}_k = \frac{VP_k}{VP_k + FN_k}, \qquad F1_k = \frac{2\, \text{Precisión}_k\, \text{Sensibilidad}_k}{\text{Precisión}_k + \text{Sensibilidad}_k}.$$
La **exactitud** es $\sum_k VP_k / N$ y el **F1 macro** es $\frac{1}{K} \sum_k F1_k$; este último pesa igual a todas las clases, por eso es la métrica principal (una red que ignorara otras actividades tendría buena exactitud pero mal F1 macro). Para la alerta, con puntaje $a = p_{\text{escribir}} + p_{\text{hablar}} + p_{\text{otras}}$ y umbral $u$, una **falsa alarma** es una imagen sin distracción con $a \ge u$, y una **distracción no detectada** es una imagen con distracción y $a < u$.

### Grad-CAM {#sec-m2-fund-gradcam}

Sean $A^k \in \mathbb R^{H \times W}$ los mapas de activación de la última capa convolucional e $y^c$ el *logit* de la clase $c$ [@selvaraju2017]. El peso de cada mapa es el promedio espacial de su gradiente,
$$\alpha_k^c = \frac{1}{HW} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}},$$
y el mapa es $L^c = \mathrm{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$. La ReLU conserva solo las regiones que **aumentan** la puntuación de la clase. $L^c$ se interpola al tamaño de la imagen y se reescala a $[0, 1]$ para superponerlo.
