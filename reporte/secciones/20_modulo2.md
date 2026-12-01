# Módulo 2: clasificación de conducción distractiva {#sec-m2}

## Datos: procedencia, construcción y aumento {#sec-m2-datos}

El *Multi-Class Driver Behavior Image Dataset* reúne imágenes capturadas en Dhaka, Bangladesh [@afridi2024]. @afridi2025 documentan el uso de dos cámaras de celular para registrar a 178 conductores durante 30 días, en buses públicos y vehículos particulares. Las capturas se realizaron desde distintos ángulos y bajo diferentes condiciones de iluminación. Los autores clasificaron manualmente las imágenes en cinco categorías, que se presentan en la @tbl-m2-clases.

Antes de publicar el conjunto, los autores ampliaron la colección mediante rotación, reflejo horizontal, zoom, cambios de brillo y recorte. Las imágenes transformadas se almacenaron junto con las originales y conservaron su etiqueta. Como el ZIP carece de un identificador que vincule cada variante con su foto de origen, auditamos los duplicados y casi duplicados antes de dividir las imágenes en entrenamiento, validación y prueba.

Tabla: Número de imágenes publicadas y legibles por clase {#tbl-m2-clases}

| Clase | Archivos publicados | Imágenes legibles |
|---|---:|---:|
| Conducción segura | 1.679 | 1.679 |
| Giro | 1.343 | 1.339 |
| Escribir en el teléfono | 1.561 | 1.561 |
| Hablar por teléfono | 1.513 | 1.513 |
| Otras actividades | 1.190 | 1.184 |
| **Total** | **7.286** | **7.276** |

Nota. Elaboración propia con datos de @afridi2024. Se excluyeron diez archivos JPEG ilegibles, cuatro de giro y seis de otras actividades. Evidencia: `modulo2_conduccion/results/inventario.json`.

Entre las 7.276 imágenes legibles se encontraron 34 resoluciones distintas (@tbl-m2-resoluciones). La de 640 × 480 píxeles es la más frecuente en las cinco clases y representa el 91,1 % del conjunto. El ancho varía entre 576 y 4.096 píxeles y el alto entre 384 y 4.160. Los conteos provienen de `data/processed/particiones.csv` y las dimensiones corresponden al ancho y alto almacenados en el ZIP antes de corregir la orientación EXIF.

Tabla: Número de imágenes legibles por resolución original y clase {#tbl-m2-resoluciones}

| Resolución (px) | Segura | Giro | Escribir | Hablar | Otras | Total |
|---|---:|---:|---:|---:|---:|---:|
| 640 × 480 | 1.531 | 1.187 | 1.505 | 1.434 | 972 | 6.629 |
| 683 × 384 | 24 | 61 | 14 | 24 | 60 | 183 |
| 3072 × 4096 | 44 | 39 | 17 | 21 | 61 | 182 |
| 2460 × 3280 | 32 | 30 | 16 | 18 | 39 | 135 |
| 4096 × 3072 | 17 | 14 | 9 | 11 | 29 | 80 |
| 4032 × 3024 | 9 | 6 | 0 | 5 | 12 | 32 |
| 720 × 1280 | 6 | 0 | 0 | 0 | 2 | 8 |
| 576 × 720 | 1 | 0 | 0 | 0 | 0 | 1 |
| 611 × 964 | 1 | 0 | 0 | 0 | 0 | 1 |
| 614 × 952 | 1 | 0 | 0 | 0 | 0 | 1 |
| 616 × 900 | 1 | 0 | 0 | 0 | 0 | 1 |
| 618 × 918 | 1 | 0 | 0 | 0 | 0 | 1 |
| 619 × 894 | 1 | 0 | 0 | 0 | 0 | 1 |
| 621 × 794 | 1 | 0 | 0 | 0 | 0 | 1 |
| 622 × 783 | 1 | 0 | 0 | 0 | 0 | 1 |
| 622 × 888 | 0 | 0 | 0 | 0 | 1 | 1 |
| 622 × 931 | 0 | 0 | 0 | 0 | 1 | 1 |
| 623 × 842 | 0 | 0 | 0 | 0 | 1 | 1 |
| 623 × 856 | 1 | 0 | 0 | 0 | 0 | 1 |
| 624 × 818 | 1 | 0 | 0 | 0 | 0 | 1 |
| 624 × 867 | 0 | 0 | 0 | 0 | 1 | 1 |
| 625 × 820 | 0 | 1 | 0 | 0 | 0 | 1 |
| 625 × 824 | 1 | 0 | 0 | 0 | 0 | 1 |
| 628 × 916 | 0 | 0 | 0 | 0 | 1 | 1 |
| 629 × 863 | 1 | 0 | 0 | 0 | 0 | 1 |
| 953 × 1280 | 1 | 0 | 0 | 0 | 0 | 1 |
| 1200 × 1200 | 0 | 0 | 0 | 0 | 1 | 1 |
| 2371 × 3310 | 1 | 0 | 0 | 0 | 0 | 1 |
| 2395 × 2938 | 0 | 1 | 0 | 0 | 0 | 1 |
| 2462 × 2939 | 1 | 0 | 0 | 0 | 0 | 1 |
| 2519 × 2738 | 1 | 0 | 0 | 0 | 0 | 1 |
| 2565 × 3707 | 0 | 0 | 0 | 0 | 1 | 1 |
| 3120 × 4160 | 0 | 0 | 0 | 0 | 1 | 1 |
| 3280 × 2460 | 0 | 0 | 0 | 0 | 1 | 1 |
| **Total** | **1.679** | **1.339** | **1.561** | **1.513** | **1.184** | **7.276** |

Nota. Elaboración propia con datos de @afridi2024. Evidencia: `modulo2_conduccion/results/inventario.json`.

## Caso de uso {#sec-m2-caso-uso}

El conductor del bus intermunicipal recibe la primera alerta en la cabina. Con el vehículo en movimiento y el rostro y las manos visibles, el sistema examina cinco imágenes por segundo. Como hipótesis de diseño para el piloto, emite un sonido breve si detecta distracción en al menos tres de las últimas cinco observaciones. El conductor puede soltar el teléfono y volver a mirar la vía. Si la conducta persiste o se repite, el centro de operaciones revisa el evento y contacta al conductor cuando sea seguro. El sistema se limita a alertar y registrar eventos. Un giro normal se interpreta como parte de la maniobra.

Se propone una cámara fija con vista al rostro, las manos, el volante y el regazo, protegida frente a vibración y apta para contraluz y baja iluminación. El procesamiento local permite funcionar sin cobertura. Una cámara tapada o un encuadre inutilizable se registran como problemas de disponibilidad. Para el seguimiento operativo se propone guardar hora, vehículo y tipo de evento, con una política de acceso y retención si se conservan imágenes.

La MobileNetV3-Small con ajuste fino registró una latencia de inferencia p95 de 12,09 ms en CPU con un hilo, por debajo del presupuesto de 200 ms por imagen. El presupuesto del piloto incluye captura, preprocesamiento e inferencia. Su cumplimiento de extremo a extremo y el tiempo hasta la alerta de tres de cinco cuadros deben medirse en el hardware de la flota.

## Análisis descriptivo {#sec-m2-descriptivo}

### Balance de clases

El análisis se realizó sobre las 7.276 imágenes legibles del conjunto. Conducción segura fue la clase más frecuente, con 1.679 imágenes (23,1 %), y otras actividades fue la menos frecuente, con 1.184 (16,3 %). La relación entre ambas fue de 1,42 a 1. Las cinco clases están representadas en entrenamiento, validación y prueba, como se muestra en la @fig-m2-distribucion.

![Distribución de imágenes por clase y partición](modulo2_conduccion/figures/distribucion.png){#fig-m2-distribucion}

Nota. Elaboración propia con datos de @afridi2024.

### Iluminación

Se calculó la intensidad media en escala de grises de cada imagen, en una escala de 0 a 255. La @tbl-m2-luminancia resume la distribución de esos valores por clase mediante los percentiles P10, P50 y P90. Escribir y hablar por teléfono presentaron medianas cercanas, de 91,1 y 91,5, respectivamente. Otras actividades presentó el intervalo P10–P90 más amplio, de aproximadamente 36,6 puntos. La intensidad media describe la imagen completa. En una toma a contraluz, una ventana brillante puede elevar el promedio aunque el rostro del conductor quede en sombra.

Tabla: Proporción de imágenes legibles y percentiles de luminancia por clase {#tbl-m2-luminancia}

| Clase | Proporción (%) | P10 | P50 | P90 |
|---|---:|---:|---:|---:|
| Conducción segura | 23,1 | 81,7 | 91,2 | 107,5 |
| Giro | 18,4 | 81,9 | 92,5 | 112,6 |
| Escribir en el teléfono | 21,5 | 79,8 | 91,1 | 104,1 |
| Hablar por teléfono | 20,8 | 80,2 | 91,5 | 104,9 |
| Otras actividades | 16,3 | 82,4 | 95,8 | 119,0 |

Nota. Elaboración propia con datos de @afridi2024. Evidencia: `modulo2_conduccion/results/inventario.json`.

### Ángulo de cámara y tipo de vehículo

En la @fig-m2-muestra se observan vistas laterales y oblicuas, así como diferencias de encuadre entre cabinas. Las vistas laterales pueden facilitar la observación de ambas manos. En tomas más cerradas, el volante o el borde del encuadre pueden ocultar el regazo y el teléfono. También se observan ventanas iluminadas junto a rostros en sombra. Como el conjunto carece de etiquetas verificadas de vehículo, ángulo y sesión, estas observaciones son cualitativas y se limitan a las imágenes examinadas.

![Ejemplos representativos de cada clase en el conjunto de prueba](modulo2_conduccion/figures/muestra_clases.jpg){#fig-m2-muestra}

Nota. Imágenes de @afridi2024 (licencia CC BY 4.0).

### Duplicados y casi duplicados

La inspección incluyó imágenes visualmente similares, entre ellas capturas de una misma persona y cabina con pequeños cambios de postura. La semejanza del fondo también podía hacer que dos capturas distintas parecieran duplicadas. Por eso se agruparon las coincidencias detectadas antes de construir las particiones. La @sec-m2-particion describe los criterios de similitud y la auditoría de cruces entre entrenamiento, validación y prueba.

### Hipótesis y contraste con el modelo seleccionado

Antes del entrenamiento se plantearon cuatro hipótesis a partir de las imágenes. Se contrastaron con la matriz de confusión de MobileNetV3-Small con ajuste fino en el conjunto de prueba (@fig-m2-confusion). Cada porcentaje se calcula sobre el número de imágenes de la clase real.

* **Giro y conducción segura.** Se esperaba confusión cuando el cambio más visible era la dirección de la mirada. En prueba, la confusión directa fue poco frecuente. Cuatro de 336 imágenes de conducción segura se predijeron como giro (1,2 %) y cinco de 263 giros se predijeron como conducción segura (1,9 %).
* **Escribir por teléfono y otras actividades.** Se esperaba confusión cuando el teléfono quedaba oculto o el conductor miraba hacia abajo. La confusión apareció en ambos sentidos. Veinticuatro de 332 imágenes de escritura se clasificaron como otras actividades (7,2 %) y diez de 236 imágenes de otras actividades se clasificaron como escritura (4,2 %).
* **Hablar por teléfono y otras actividades.** Se esperaba que gestos como apoyar la mano en la cara pudieran parecerse a hablar por teléfono. Veintitrés de 302 imágenes de conversación se clasificaron como otras actividades (7,6 %) y 26 de 236 imágenes de otras actividades se clasificaron como conversación (11,0 %). La matriz muestra la confusión entre las clases. Para identificar los gestos que aparecen en esos errores se requiere revisar las imágenes.
* **Heterogeneidad de otras actividades.** Se esperaba menor sensibilidad en esta clase por la diversidad de conductas que agrupa. El modelo acertó en 142 de 236 casos (60,2 %), la menor sensibilidad de las cinco clases. Además, predijo otras actividades en 108 de 336 imágenes de conducción segura (32,1 %). Esta fue la confusión fuera de la diagonal más frecuente.

## Partición sin fuga de información {#sec-m2-particion}

Los duplicados exactos se identificaron con SHA-256. Para detectar casi duplicados se compararon hashes perceptuales de 63 bits, construidos sobre los coeficientes de baja frecuencia de una transformada discreta del coseno en escala de grises. Se examinaron hasta 20 vistas por imagen, incluidas versiones reflejadas, rotadas y con recorte central. La coincidencia exigió distancia de Hamming de hasta 20 bits y correlación de píxeles centrales de al menos 0,94 en la misma vista. Se adoptó ese criterio tras revisar pares que una configuración más estricta dejaba en particiones distintas.

Los pares similares se reunieron en componentes conexas. Con `StratifiedGroupKFold` y semilla 42 se construyeron diez pliegues agrupados y estratificados. Se asignaron siete a entrenamiento, uno a validación y dos a prueba (@tbl-m2-particion). El manifiesto se reutilizó en todos los modelos.

Tabla: Imágenes legibles por clase y partición {#tbl-m2-particion}

| Clase | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Conducción segura | 1.175 | 168 | 336 |
| Giro | 944 | 132 | 263 |
| Escribir en el teléfono | 1.077 | 152 | 332 |
| Hablar por teléfono | 1.064 | 147 | 302 |
| Otras actividades | 829 | 119 | 236 |
| **Total** | **5.089** | **718** | **1.469** |

Nota. Elaboración propia con datos de @afridi2024. Evidencia: `modulo2_conduccion/data/processed/particiones.csv`.

La regla visual identificó 99.449 pares y se formaron 890 grupos. La auditoría posterior registró cero duplicados exactos y cero coincidencias visuales entre particiones según los criterios descritos. El ZIP carece de identificadores de conductor, sesión y vehículo, por lo que pueden persistir dependencias que la regla de similitud no detecte.

## Modelo de referencia {#sec-m2-referencia}

Se usó MobileNetV3-Small [@howard2019] preentrenada en ImageNet [@deng2009] y congelada. Tras retirar su clasificador se conservaron 576 características por imagen después del promedio espacial global. El preprocesamiento convirtió las imágenes a RGB, redimensionó el lado corto a 256 píxeles, aplicó un recorte central de 224 × 224 y normalizó por canal con las estadísticas de ImageNet. Las características se estandarizaron con estadísticas del conjunto de entrenamiento y se ajustó una regresión logística multinomial con penalización L2. Se probó $C \in \{0{,}01;\ 0{,}1;\ 1{,}0\}$ y se eligió $C = 0{,}01$ por F1 macro de validación. El clasificador tiene 2.885 coeficientes e interceptos entrenables. Obtuvo 64,76 % de exactitud y F1 macro de 0,652 en validación. En 1.469 imágenes de prueba alcanzó 66,10 % de exactitud y F1 macro de 0,674. Su confusión más frecuente fue predecir otras actividades en 143 de las 336 imágenes de conducción segura (42,6 %), como se ve en la @fig-m2-confusion-referencia.

Las 30 repeticiones permutaron el orden de entrenamiento con semillas 0 a 29. El F1 macro de validación fue 0,651889 en todas ellas a seis decimales. Esta estabilidad corresponde al ajuste con L-BFGS sobre características y particiones fijas. En una CPU con dos hilos, extraer características tomó 116,9 s y el experimento completo tomó 163,5 s.

![Matriz de confusión de la regresión logística en prueba](modulo2_conduccion/figures/baseline_confusion.png){#fig-m2-confusion-referencia}

Nota. Elaboración propia con datos de @afridi2024. Evidencia: `modulo2_conduccion/results/baseline_metricas.json`.

## Redes neuronales {#sec-m2-redes}

Se construyeron y compararon dos redes neuronales: (a) una red convolucional diseñada y entrenada desde cero, y (b) una red preentrenada en ImageNet ajustada al problema (*transfer learning*). Ambas usan exactamente la misma partición sin fuga (@sec-m2-particion) y el mismo protocolo que la regresión logística de referencia: los hiperparámetros, la parada temprana y la elección del mejor modelo se decidieron con el F1 macro del conjunto de validación, y el conjunto de prueba se usó solo para reportar.

**Presupuesto de cómputo.** El entrenamiento se hizo con PyTorch [@paszke2019] en la GPU gratuita de Google Colab (NVIDIA T4), con las dos redes entrenándose en paralelo en sesiones independientes; el código se verificó antes en los computadores del equipo con un modo de demostración de menos de dos minutos. Por el costo de hardware y los límites de uso de Colab, el presupuesto se redujo frente al protocolo general del equipo: la búsqueda probó 10 configuraciones para la red propia (hasta 20 épocas, entrada de 128 × 128) y 8 para el ajuste fino (hasta 8 épocas, entrada de 224 × 224), y la configuración final de ambas redes se entrenó con 10 semillas en lugar de 30. Las dos redes se evalúan con el mismo número de semillas, de modo que la comparación entre ellas es justa; lo que se reduce es la precisión con la que se estima la variación entre semillas.

### Arquitecturas {#sec-m2-arquitecturas}

**(a) Red convolucional propia.** Sigue un diseño tipo VGG compacto. Cada bloque aplica dos convoluciones 3 × 3 con relleno 1, cada una seguida de normalización por lotes y ReLU, y termina con un *max pooling* 2 × 2 que reduce a la mitad la resolución espacial. El número de filtros se duplica en cada bloque. La búsqueda eligió 4 bloques con un ancho inicial de 16 filtros, de modo que una imagen de 128 × 128 × 3 pasa a mapas de 64 × 64 × 16, 32 × 32 × 32, 16 × 16 × 64 y 8 × 8 × 128 (@fig-m2-arq-propia). Un *global average pooling* resume cada uno de los 128 mapas en un número; siguen un *dropout* con $p = 0{,}077$ y una capa lineal de 128 a 5 salidas, convertidas en probabilidades con softmax. El modelo tiene 294.645 parámetros entrenables y su archivo ocupa 1,14 MB. El *global average pooling*, en lugar de capas densas grandes, mantiene el número de parámetros bajo, lo que reduce el riesgo de sobreajuste con unas 5.000 imágenes de entrenamiento.

![Arquitectura de la red convolucional diseñada desde cero](modulo2_conduccion/figures/scratch_arquitectura.png){#fig-m2-arq-propia}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/scratch_arquitectura.txt`.

**(b) Red preentrenada con ajuste fino.** La búsqueda eligió MobileNetV3-Small [@howard2019] entre tres arquitecturas livianas (MobileNetV3-Small, MobileNetV3-Large y EfficientNet-B0 [@tan2019]). Se conservan sus capas convolucionales con los pesos de ImageNet y se reemplaza la última capa del clasificador por una nueva de 1024 a 5 salidas (cabeza: lineal 576 → 1024, Hardswish, *dropout* con $p = 0{,}033$ y lineal 1024 → 5), como muestra la @fig-m2-arq-fino. Se ajustan todos los parámetros (1.522.981), pero con tasas de aprendizaje discriminativas: la cabeza nueva aprende con $\eta = 2{,}93 \times 10^{-4}$ y la red base con $\eta \cdot m = 2{,}87 \times 10^{-5}$ ($m = 0{,}098$), unas diez veces más despacio, para adaptar los rasgos de ImageNet sin destruirlos. El archivo ocupa 5,94 MB, muy por debajo del límite de 100 MB de la aplicación web, y la elección de una arquitectura liviana es coherente con el equipo embebido del caso de uso.

![Arquitectura de la red con ajuste fino (MobileNetV3-Small)](modulo2_conduccion/figures/transfer_arquitectura.png){#fig-m2-arq-fino}

Nota. Elaboración propia a partir de @howard2019. Evidencia: `modulo2_conduccion/results/transfer_arquitectura.txt`.

**Entrenamiento común.** Ambas redes minimizan la entropía cruzada (con suavizado de etiquetas [@szegedy2016] cuando la búsqueda lo elige) en lotes de 64 imágenes, con una época de calentamiento lineal de la tasa de aprendizaje seguida de un decaimiento coseno [@loshchilov2017], precisión mixta en la GPU y parada temprana: si el F1 macro de validación no mejora en 4 épocas, el entrenamiento se detiene y se conservan los pesos de la mejor época. El aumento de datos se aplica en línea solo al entrenamiento, en dos niveles: leve (recorte aleatorio que conserva entre el 80 % y el 100 % del área, espejo horizontal, rotación de hasta ±7° y variación moderada de brillo, contraste y saturación) y fuerte (recorte desde el 60 % del área, rotación de hasta ±15°, variación de color más amplia y borrado aleatorio de un parche con probabilidad 0,25 [@zhong2020]). El espejo horizontal es coherente con el conjunto, que ya incluye versiones espejadas publicadas por los autores.

### Búsqueda de hiperparámetros {#sec-m2-busqueda}

**Método y justificación.** Se usó Optuna [@akiba2019] con el muestreador TPE (*Tree-structured Parzen Estimator*; @bergstra2011) y poda por mediana. TPE construye dos densidades sobre el espacio de búsqueda, una con las configuraciones que dieron mejor F1 y otra con las demás, y propone nuevas configuraciones donde el cociente entre ambas es alto; la poda detiene, desde la cuarta época, las configuraciones cuyo F1 de validación va por debajo de la mediana de las anteriores en la misma época. Frente a una búsqueda en malla, este esquema explora rangos continuos (por ejemplo, la tasa de aprendizaje en escala logarítmica) y gasta menos cómputo en configuraciones malas, lo que es decisivo con un presupuesto limitado.

Hay una precisión importante: TPE empieza con una fase de arranque de 8 configuraciones muestreadas al azar antes de modelar el espacio. Con el presupuesto reducido, la búsqueda del ajuste fino (8 configuraciones) quedó completamente en esa fase, es decir, fue una búsqueda aleatoria; en la red propia, las 2 últimas de las 10 configuraciones fueron guiadas por TPE, y la mejor resultó ser precisamente una de ellas (la configuración 9). La búsqueda aleatoria también está justificada: @bergstra2012 muestran que, cuando solo unos pocos hiperparámetros influyen mucho en el desempeño, es más eficiente que la búsqueda en malla con el mismo número de pruebas. La @tbl-m2-busqueda resume el espacio explorado y la mejor configuración de cada red.

Tabla: Espacio de búsqueda y mejor configuración de cada red (F1 macro en validación) {#tbl-m2-busqueda}

| Hiperparámetro | Rango explorado | Red propia | Ajuste fino |
|---|---|---|---|
| Tasa de aprendizaje $\eta$ | $10^{-4}$–$3 \cdot 10^{-3}$ (propia), $10^{-5}$–$3 \cdot 10^{-3}$ (fino) | $1{,}10 \times 10^{-3}$ | $2{,}93 \times 10^{-4}$ |
| Optimizador | AdamW / SGD con Nesterov ($\mu = 0{,}9$) | AdamW | AdamW |
| *Weight decay* | $10^{-6}$–$5 \times 10^{-2}$ | $3{,}0 \times 10^{-6}$ | $1{,}7 \times 10^{-6}$ |
| *Dropout* | 0–0,5 | 0,077 | 0,033 |
| Aumento de datos | leve / fuerte | fuerte | fuerte |
| Suavizado de etiquetas | 0–0,15 | 0,143 | 0,121 |
| Pesos por clase en la pérdida | sí / no | no | no |
| Arquitectura (propia) | ancho $\in \{16, 32, 48\}$, bloques $\in \{3, 4, 5\}$ | 16 filtros, 4 bloques | – |
| Arquitectura (fino) | MobileNetV3-S / -L, EfficientNet-B0 | – | MobileNetV3-Small |
| Multiplicador de $\eta$ de la red base | 0,01–1 | – | 0,098 |
| Configuraciones probadas (completas / podadas) | | 10 (7 / 3) | 8 (7 / 1) |
| Tiempo de la búsqueda | | 40 min | 43 min |
| F1 macro de validación de la mejor | | 0,648 | 0,719 |

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/busqueda_scratch.csv`, `busqueda_transfer.csv`, `mejor_scratch.json` y `mejor_transfer.json`.

Las dos búsquedas coinciden en varias decisiones: AdamW [@loshchilov2019], el aumento de datos fuerte, un suavizado de etiquetas alto (0,12–0,14), un *weight decay* casi nulo y no usar pesos por clase, lo que es consistente con un conjunto casi balanceado (razón de 1,42 entre la clase mayor y la menor). Estas coincidencias describen las configuraciones ganadoras, pero no indican por sí solas qué decisiones pesaron más; el análisis de importancia de las figuras siguientes permite precisarlo.

![Historia de la búsqueda de la red propia: F1 macro de validación por configuración](modulo2_conduccion/figures/optuna_historia_scratch.png){#fig-m2-historia-propia}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/optuna_scratch.db`.

![Historia de la búsqueda del ajuste fino](modulo2_conduccion/figures/optuna_historia_transfer.png){#fig-m2-historia-fino}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/optuna_transfer.db`.

En la red propia (@fig-m2-historia-propia) el F1 macro de validación de las configuraciones completadas oscila entre ≈ 0,23 y ≈ 0,65. La búsqueda parte de ≈ 0,48 (configuración 0), sube a ≈ 0,60 en la configuración 2 y se mantiene en esa meseta hasta que la configuración 9, una de las dos guiadas por TPE tras la fase aleatoria de arranque, alcanza el máximo (≈ 0,65). Las configuraciones 1, 3 y 4 quedan muy por debajo (0,23–0,32). Como las ocho primeras configuraciones se muestrearon al azar, la buena configuración 6 no puede atribuirse al muestreador; lo que sí se observa es que la mejor de todas surgió cuando TPE empezó a modelar el espacio. Con solo 10 configuraciones, la búsqueda exploró una parte limitada del espacio, y es razonable esperar mejoras con un presupuesto mayor.

En el ajuste fino (@fig-m2-historia-fino), cuya búsqueda fue completamente aleatoria, la dispersión es mucho mayor (≈ 0,16 a ≈ 0,72). La mejor configuración aparece pronto, en la 2 (≈ 0,72), y ninguna de las siguientes la supera. Las configuraciones 1, 3 y 4 quedan en ≈ 0,16, un valor igual o inferior al de una clasificación aleatoria entre cinco clases (≈ 0,20), lo que indica entrenamientos que no lograron aprender. El ajuste fino resulta, por tanto, muy sensible a los hiperparámetros: la misma arquitectura puede producir la mejor o la peor configuración de la búsqueda, lo que justifica haber optimizado cuidadosamente la tasa de aprendizaje y el optimizador.

Las configuraciones que no aparecen en las figuras (5, 7 y 8 en la red propia; 7 en el ajuste fino) fueron podadas por no alcanzar la mediana de las anteriores. El mejor ajuste fino supera a la mejor red propia (≈ 0,72 frente a ≈ 0,65), en línea con lo esperable al aprovechar características preentrenadas. Sin embargo, estos valores corresponden al mejor de pocos ensayos sobre un mismo conjunto de validación y son, por tanto, optimistas; la comparación definitiva se basa en el conjunto de prueba y en las 10 semillas de cada modelo (@tbl-m2-comparacion).

![Importancia de los hiperparámetros en la búsqueda de la red propia](modulo2_conduccion/figures/optuna_importancia_scratch.png){#fig-m2-importancia-propia}

Nota. Elaboración propia; importancia estimada con fANOVA en Optuna [@akiba2019].

![Importancia de los hiperparámetros en la búsqueda del ajuste fino](modulo2_conduccion/figures/optuna_importancia_transfer.png){#fig-m2-importancia-fino}

Nota. Elaboración propia; importancia estimada con fANOVA en Optuna [@akiba2019].

En ambas búsquedas la importancia, estimada por Optuna con el método fANOVA sobre las configuraciones completadas, se concentra en un grupo pequeño de hiperparámetros y es prácticamente nula (< 0,01) para el resto. En la red propia (@fig-m2-importancia-propia) el más influyente es la tasa de aprendizaje (`lr`, ≈ 0,39), seguida de tres hiperparámetros de regularización: el suavizado de etiquetas (*label smoothing*, ≈ 0,24), el decaimiento de pesos (*weight decay*, ≈ 0,20) y el *dropout* (≈ 0,17). Llama la atención que la profundidad y el ancho (`depth`, `width`) tengan importancia casi nula: dentro de los rangos explorados, el desempeño dependió más de cómo se entrena (paso de optimización y regularización) que de cuán grande es la red.

En el ajuste fino (@fig-m2-importancia-fino) el reparto es más parejo: `lr` (≈ 0,24), *label smoothing* (≈ 0,22), *dropout* (≈ 0,19), `backbone_mult` (≈ 0,18) y *weight decay* (≈ 0,17) pesan de forma similar, sin un único hiperparámetro dominante. Que `backbone_mult` aparezca entre los relevantes es coherente con que, al descongelar una red preentrenada, importe cuánto se permite modificar sus pesos frente a los de la cabeza nueva. En la red propia, `lr` y los tres hiperparámetros de regularización concentran prácticamente toda la importancia; en el ajuste fino suman ≈ 0,8, y el resto corresponde casi por completo a `backbone_mult`. En ambas búsquedas, el optimizador, la arquitectura (`arch`), los pesos de clase (`class_weights`) y el nivel de aumento de datos (`aug`) quedan por debajo de 0,01. Esto matiza la coincidencia observada en las configuraciones ganadoras, que usaron AdamW y aumento fuerte: con este presupuesto no hay evidencia de que esas dos elecciones hayan sido determinantes.

Estos valores deben leerse con cautela. Con 8–10 configuraciones lanzadas (solo 7 completadas en cada búsqueda) y 9 hiperparámetros, hay más hiperparámetros que observaciones, así que la importancia es una estimación aproximada: un valor < 0,01 significa «sin efecto detectable con este presupuesto», no que el hiperparámetro sea irrelevante. Además, la importancia es relativa a los rangos explorados, suma 1 entre hiperparámetros y no indica en qué sentido influye cada uno (por ejemplo, si conviene un `lr` alto o bajo).

### Comparación de modelos y variación entre semillas {#sec-m2-semillas}

La configuración ganadora de cada red se reentrenó con 10 semillas (0 a 9), que cambian la inicialización de la cabeza o de toda la red, el orden de los lotes y los aumentos aleatorios. Como modelo representativo de cada red se guardó el de la semilla con F1 de validación mediano (semilla 2 para la red propia y semilla 0 para el ajuste fino). La @tbl-m2-comparacion resume los tres modelos.

Tabla: Comparación de modelos {#tbl-m2-comparacion}

| Modelo | F1 macro val. | Exactitud prueba | F1 macro prueba | Rango F1 prueba | Parámetros entrenables | Latencia p95 (ms) | Tamaño (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regresión logística\* | 0,652 | 0,661 | 0,674 | – | 2.885 | – | – |
| CNN desde cero | 0,622 ± 0,124 | 0,628 ± 0,114 | 0,626 ± 0,139 | 0,235–0,720 | 294.645 | 18,1 | 1,14 |
| Ajuste fino | 0,715 ± 0,016 | 0,747 ± 0,017 | 0,745 ± 0,013 | 0,716–0,761 | 1.522.981 | 12,1 | 5,94 |

Nota. Elaboración propia. Media ± desviación estándar sobre 10 semillas para las redes; la regresión logística es determinista. La elección del mejor modelo se hace con validación. \*Sobre características de MobileNetV3-Small congelada. Ajuste fino: MobileNetV3-Small. Evidencia: `modulo2_conduccion/results/comparacion_modelos.csv`, `scratch_semillas.csv` y `transfer_semillas.csv`.

**El ajuste fino es el mejor modelo.** Tiene el mayor F1 macro de validación (0,715), que es el criterio de selección, y en prueba alcanza un F1 macro medio de 0,745 y una exactitud de 0,747. Supera a la regresión logística en 0,071 puntos de F1 macro y a la red propia en 0,120. La ventaja no es un efecto del azar: incluso su peor semilla (0,716) supera a la regresión logística (0,674), y su desviación entre semillas (0,013) es mucho menor que esas diferencias. El modelo guardado (semilla 0) obtiene en prueba una exactitud de 0,761 y un F1 macro de 0,760, y es el que usa la aplicación web. Además es el más rápido: 12,1 ms por imagen en CPU en el percentil 95, muy por debajo del presupuesto de 200 ms del caso de uso.

La ventaja del ajuste fino frente a la regresión logística, que usa la misma familia de red pero congelada, muestra el valor de adaptar las capas convolucionales al dominio: la red ya no solo reconoce rasgos genéricos de ImageNet, sino que aprende a fijarse en manos, teléfonos y posturas. Frente a la red propia, la diferencia refleja que unas 5.000 imágenes son pocas para aprender desde cero rasgos visuales tan ricos como los que la red preentrenada obtuvo de más de un millón de imágenes.

**La red propia es inestable entre semillas.** Su media en prueba (0,626) queda por debajo de la regresión logística, pero esa cifra está dominada por una semilla atípica: con la semilla 5 el entrenamiento no despegó (F1 de validación de 0,292 y de prueba de 0,235), y la parada temprana lo detuvo en la época 5. Sin esa semilla, la red propia obtiene un F1 macro de prueba de 0,669 ± 0,025, al nivel de la regresión logística (0,674) y aún 0,08 puntos por debajo del ajuste fino; su mejor semilla llega a 0,720. El resultado se reporta con las 10 semillas, sin excluir ninguna, porque la inestabilidad es en sí misma un hallazgo: una red entrenada desde cero con pocos datos depende mucho de la inicialización, y en una implementación real habría que entrenar varias veces y validar antes de desplegar. El ajuste fino, en cambio, parte siempre de los mismos pesos preentrenados y por eso varía diez veces menos.

**Validación frente a prueba.** En el ajuste fino el F1 de prueba (0,745) es algo mayor que el de validación (0,715). No indica un error: la validación tiene solo 718 imágenes y la prueba 1.469, de modo que la estimación de validación es más ruidosa, y la partición por grupos hace que cada conjunto contenga conductores y escenas distintos con dificultad algo diferente.

**Costo computacional.** La red propia tardó en promedio 24,6 s por época y 16,3 épocas por semilla (67 min para las 10 semillas); el ajuste fino, 47 s por época y siempre las 8 épocas (63 min). Que todas las semillas del ajuste fino usaran las 8 épocas sin activar la parada temprana sugiere que más épocas podrían mejorarlo un poco más; es una línea de trabajo si se dispone de más cómputo.

![F1 macro en prueba por semilla para cada red; la línea punteada es la regresión logística](modulo2_conduccion/figures/semillas_boxplot.png){#fig-m2-semillas}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/scratch_semillas.csv` y `transfer_semillas.csv`.

La @fig-m2-semillas muestra el F1 macro en prueba de 10 semillas por red. Las cajas están claramente separadas: el ajuste fino se concentra en ≈ 0,74–0,75 con muy poca dispersión, mientras que la red propia tiene mediana ≈ 0,67 y una dispersión aproximadamente el doble de amplia (sin contar el atípico). Casi no hay solapamiento: solo la mejor semilla de la red propia (0,720) alcanza a superar, por muy poco, a la peor del ajuste fino (0,716).

El atípico de la semilla 5 en la red propia (≈ 0,24) no es ruido ordinario: es un entrenamiento que no logró despegar y termina cerca del nivel del azar para cinco clases, lo que indica que entrenar desde cero con esta configuración es sensible a la inicialización. Se reporta tal cual, sin descartarlo, y las estadísticas se presentan con y sin esa semilla. En el ajuste fino aparece un atípico leve (≈ 0,72) que aun así supera a la regresión logística, coherente con que partir de pesos preentrenados estabiliza el entrenamiento.

La línea de la regresión logística (0,674) cae dentro de la caja de la red propia, cuya mediana queda ligeramente por debajo de ella; solo una minoría de las semillas (3 de 10) la supera. Es decir, entrenar desde cero no mejora de forma clara a un clasificador lineal sobre características preentrenadas congeladas, mientras que el ajuste fino la supera en promedio en ≈ 0,07 de F1 macro, y todas sus semillas quedan por encima de ella. Al ser determinista, la regresión logística no tiene variabilidad entre semillas, por eso se dibuja como una línea. Finalmente, la variabilidad mostrada refleja la inicialización y el orden de los datos con una partición fija, no la que produciría otra partición.

![Curvas de aprendizaje de la red propia (línea gruesa: modelo guardado, semilla 2)](modulo2_conduccion/figures/scratch_curvas_aprendizaje.png){#fig-m2-curvas-propia}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/scratch_curvas.csv`.

![Curvas de aprendizaje del ajuste fino (línea gruesa: modelo guardado, semilla 0)](modulo2_conduccion/figures/transfer_curvas_aprendizaje.png){#fig-m2-curvas-fino}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/transfer_curvas.csv`.

**Red propia (@fig-m2-curvas-propia).** La pérdida de entrenamiento baja de forma monótona (≈ 1,6 a ≈ 0,75 en 20 épocas), mientras que la de validación es muy ruidosa al inicio (picos de ≈ 2,3 en el modelo guardado y de ≈ 3,8 en alguna semilla) y se estabiliza hacia ≈ 0,9 desde la época 16. Las dos pérdidas no son del todo comparables: la de entrenamiento incluye el suavizado de etiquetas ($\varepsilon = 0{,}143$), el *dropout* y el aumento de datos, mientras que la de validación es la entropía cruzada sin ninguno de ellos. Aun así, no aparece el patrón clásico de sobreajuste (pérdida de validación que sube mientras la de entrenamiento baja): la validación se mantiene estable al final. El F1 macro de validación sube de ≈ 0,1 a ≈ 0,65–0,70, con oscilaciones de hasta ≈ 0,1 entre épocas consecutivas, y parece acercarse a una meseta hacia las épocas 16–20. Cinco de las diez semillas se detuvieron antes de completar las 20 épocas por la parada temprana (en las épocas 5, 12, 13, 15 y 18). La semilla 5 es la curva que no despega: alcanzó su mejor F1 de validación (0,29) en la primera época, después empeoró, con una pérdida de validación que se dispara hasta ≈ 3,8, y la parada temprana la detuvo en la época 5 tras cuatro épocas sin mejora, lo que explica su F1 en prueba cercano al azar.

**Ajuste fino (@fig-m2-curvas-fino).** Las curvas de las semillas casi coinciden entre sí, en línea con la baja dispersión del diagrama de cajas. La pérdida de entrenamiento cae de ≈ 1,5 a ≈ 0,75 y la de validación de ≈ 1,4 a ≈ 0,85, con un descenso rápido en las tres primeras épocas y una meseta desde la quinta. En las primeras épocas la validación es incluso menor que el entrenamiento. Esto se explica sobre todo porque la pérdida de entrenamiento incluye el suavizado de etiquetas ($\varepsilon = 0{,}121$), que la eleva aunque el modelo acierte, además del *dropout* y el aumento de datos fuerte, ausentes en validación, y porque se promedia durante la época mientras el modelo todavía mejora. Al llegar a la época 8 el modelo ya no mejora de forma apreciable en validación: el F1 macro se estabiliza en ≈ 0,71 desde la época 5 y la pérdida de validación permanece plana (≈ 0,85), mientras la de entrenamiento sigue bajando lentamente. Todas las semillas completaron las 8 épocas sin activar la parada temprana, pero la meseta indica que más épocas aportarían poco y aumentarían el riesgo de sobreajuste.

En conjunto, el ajuste fino converge más rápido (en 5 épocas alcanza un F1 de validación que la red propia solo roza tras 17–20) y de forma mucho más estable, coherente con partir de pesos preentrenados.

## Evaluación {#sec-m2-evaluacion}

Esta sección evalúa en el conjunto de prueba el modelo seleccionado en la @sec-m2-redes: la red MobileNetV3-Small con ajuste fino, en la versión guardada para la aplicación (semilla 0, la de F1 de validación mediano). El conjunto de prueba tiene 1.469 imágenes que el modelo nunca vio durante el entrenamiento ni durante la selección de hiperparámetros, y que no comparten fotografías casi idénticas con las otras particiones (@sec-m2-particion). Mientras que la @tbl-m2-comparacion resume el promedio de las 10 semillas, aquí se analiza en detalle un único modelo concreto, que es el que se desplegaría.

### Métricas globales y por clase {#sec-m2-metricas}

El modelo clasifica correctamente 1.118 de las 1.469 imágenes: una exactitud de 0,761 y un F1 macro de 0,760, con una precisión macro de 0,770 y una sensibilidad macro de 0,758. Que las dos cifras sean casi iguales indica que el modelo no se apoya en acertar las clases más grandes: su desempeño es parejo en promedio. La @tbl-m2-por-clase muestra, sin embargo, que el desempeño no es igual en todas las clases.

Tabla: Métricas por clase del mejor modelo (ajuste fino) en el conjunto de prueba, comparadas con el F1 de la regresión logística de referencia {#tbl-m2-por-clase}

| Clase | Precisión | Sensibilidad | F1 | F1 ref. | Imágenes |
|---|---:|---:|---:|---:|---:|
| Conducción segura | 0,753 | 0,664 | 0,706 | 0,575 | 336 |
| Giro | 0,870 | 0,863 | 0,866 | 0,846 | 263 |
| Escribir en el teléfono | 0,890 | 0,831 | 0,860 | 0,781 | 332 |
| Hablar por teléfono | 0,899 | 0,828 | 0,862 | 0,736 | 302 |
| Otras actividades | 0,438 | 0,602 | 0,507 | 0,431 | 236 |
| **Promedio macro** | **0,770** | **0,758** | **0,760** | **0,674** | **1.469** |
| **Exactitud** | | | **0,761** | **0,661** | |

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/transfer_metricas.json` y `baseline_metricas.json`.

Las clases se agrupan en tres niveles de dificultad:

* **Giro, escribir y hablar por teléfono (F1 entre 0,860 y 0,866).** Son las clases con señales visuales más claras: un teléfono en la mano o en la oreja, o la cabeza y el volante en una posición característica de la maniobra. En las tres la precisión supera a la sensibilidad: cuando el modelo afirma que el conductor usa el teléfono, acierta en cerca del 90 % de los casos, pero se le escapa alrededor del 17 % de los usos reales.
* **Conducción segura (F1 de 0,706).** El modelo reconoce solo dos de cada tres conducciones seguras (sensibilidad de 0,664); la mayoría de las que no reconoce las envía a «otras actividades».
* **Otras actividades (F1 de 0,507).** Es la clase más difícil. Su precisión es baja (0,438): de cada 100 imágenes que el modelo etiqueta como «otras actividades», solo 44 lo son realmente.

### Matriz de confusión: dónde se equivoca el modelo {#sec-m2-confusion}

![Matriz de confusión del mejor modelo en el conjunto de prueba. Izquierda: número de imágenes. Derecha: proporción por fila (la diagonal es la sensibilidad de cada clase)](modulo2_conduccion/figures/transfer_confusion.png){#fig-m2-confusion}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/transfer_metricas.json`.

La @fig-m2-confusion muestra que los 351 errores no se reparten al azar, sino que se concentran en un patrón muy claro: «otras actividades» funciona como una clase comodín. El modelo predice esa clase para 324 imágenes, pero 182 de ellas pertenecen a otra clase; es decir, el 52 % de todos los errores consiste en enviar a «otras actividades» una imagen que no lo es. Las confusiones principales son:

* **Conducción segura → otras actividades:** 108 imágenes (el 32,1 % de las conducciones seguras). Es, de lejos, el error más frecuente.
* **Otras actividades → conducción segura:** 43 imágenes (18,2 %). Junto con la anterior, la frontera entre ambas clases concentra el 43 % de todos los errores.
* **Otras actividades → hablar por teléfono:** 26 imágenes (11,0 %).
* **Hablar → escribir en el teléfono:** 21 imágenes (7,0 %); el error inverso no ocurre ninguna vez.

La explicación más probable está en cómo se definió la clase. «Otras actividades» reúne comportamientos muy distintos entre sí, como beber, voltear hacia atrás o tener somnolencia. Varios de ellos se parecen a una conducción segura en una sola fotografía: un conductor somnoliento puede estar sentado en la misma postura que uno atento, con la diferencia en los ojos o en la inclinación de la cabeza, detalles pequeños en una imagen reducida a 224 × 224 píxeles. Otros, como beber o llevarse la mano a la cara, ponen la mano junto a la boca o la oreja, igual que al hablar por teléfono. Al ser la clase más pequeña (236 imágenes de prueba) y la más heterogénea, el modelo aprende una idea difusa de ella y termina usándola cuando una imagen no encaja con claridad en las demás. La confusión de hablar con escribir, siempre en esa dirección, es coherente con un teléfono sostenido frente a la cara en lugar de junto a la oreja, por ejemplo en altavoz.

En cambio, la confusión entre giro y conducción segura que se había planteado como hipótesis en el análisis descriptivo prácticamente no aparece: solo 4 conducciones seguras se clasifican como giro y 5 giros como conducción segura.

**Qué significan estos errores para la alerta.** No todos los errores pesan igual para la empresa. Si se agrupan las clases como en la política de alertas (sin alerta: conducción segura y giro; con alerta: escribir, hablar y otras actividades), 104 de los 351 errores ocurren dentro del grupo con alerta, por ejemplo hablar confundido con escribir, y no cambian la decisión: la alerta se dispara igual. Tomando simplemente la clase más probable, el modelo produciría 140 falsas alarmas (95 por cada 1.000 imágenes), casi todas por conducciones seguras enviadas a «otras actividades», y dejaría pasar 98 distracciones (67 por cada 1.000). La política de alertas de la @sec-m2-alertas ajusta este equilibrio con un umbral en lugar de usar solo la clase más probable.

### Comparación con el modelo de referencia {#sec-m2-vs-referencia}

El ajuste fino reduce los errores de 498 a 351 (un 30 % menos) y mejora el F1 de las cinco clases (@tbl-m2-por-clase). Las mayores ganancias están en conducción segura (+0,131) y hablar por teléfono (+0,126), justo donde la regresión logística más fallaba. La comparación de las matrices de confusión (@fig-m2-confusion-referencia y @fig-m2-confusion) muestra por qué:

* La confusión principal de la referencia, conducción segura → otras actividades, baja de 143 a 108 imágenes, y la sensibilidad de conducción segura sube de 0,482 a 0,664.
* Las imágenes de teléfono enviadas a «otras actividades» caen mucho: de 90 a 23 en hablar por teléfono y de 56 a 24 en escribir. Al ajustar sus capas convolucionales, la red aprendió a reconocer el teléfono, algo que las características genéricas de ImageNet congeladas no capturaban bien.
* La precisión de «otras actividades» sube de 0,325 a 0,438, pero la clase sigue siendo la más débil y la frontera con conducción segura sigue siendo el problema central. Además, las imágenes de otras actividades clasificadas como conducción segura aumentan de 29 a 43.

Este último punto tiene una consecuencia práctica: la referencia enviaba muchas imágenes a «otras actividades» y por eso producía más falsas alarmas (203 frente a 140), pero dejaba pasar menos distracciones (74 frente a 98). El ajuste fino es más preciso en general, pero ese intercambio entre los dos tipos de error es justamente lo que la política de alertas debe decidir según su costo.

### Ejemplos bien y mal clasificados {#sec-m2-ejemplos}

Las figuras siguientes muestran 10 imágenes de prueba bien clasificadas, elegidas al azar (dos por clase), y 10 mal clasificadas. Para los errores se eligieron, en cada clase real, los dos de mayor confianza, porque son los más informativos: muestran los casos en que el modelo se equivoca estando seguro de sí mismo.

![Diez imágenes de prueba bien clasificadas (dos por clase, al azar), con la clase real, la predicha y la confianza del modelo](modulo2_conduccion/figures/transfer_bien_clasificadas.png){#fig-m2-aciertos}

Nota. Imágenes de @afridi2024; clasificación propia. Evidencia: `modulo2_conduccion/results/transfer_bien_clasificadas.csv`.

En los aciertos (@fig-m2-aciertos), la confianza va de 0,58 a 0,99. Las más altas corresponden a escribir en el teléfono (0,99 y 0,95) y a un giro (0,95), clases con señales visuales claras. Las más bajas son las dos conducciones seguras (0,58) y una de otras actividades (0,58): incluso cuando acierta, el modelo duda en la frontera entre esas dos clases, lo que confirma lo observado en la matriz de confusión.

En los aciertos, el modelo responde a señales visuales claras y coherentes con cada conducta. En escribir en el teléfono (0,99 y 0,95) el teléfono se ve en la mano, a la altura del pecho, y la mirada se dirige hacia él; en hablar por teléfono (0,70 y 0,86) el teléfono está pegado a la oreja. En giro, el modelo acierta incluso cuando la cabeza del conductor queda fuera del encuadre (0,71), lo que sugiere que se apoya en la posición de los brazos y del volante; con la cabeza vuelta hacia la ventana, la confianza sube a 0,95. El acierto de otras actividades con mayor confianza (0,83) muestra al conductor frotándose los ojos, un gesto característico de la somnolencia. Las dos conducciones seguras son fotogramas casi idénticos del mismo conductor, con ambas manos en el volante y la mirada al frente, y aun así la confianza es de solo 0,58: incluso en un caso típico, el modelo duda en la frontera con otras actividades. Por último, nueve de los diez aciertos provienen de un mismo tipo de escena (un automóvil fotografiado con una cámara lateral desde el asiento del acompañante) y solo uno, el de otras actividades con confianza 0,58, de una cabina distinta, en la que el conductor mira hacia el asiento del acompañante; este contraste se retoma en el análisis de errores.

![Diez imágenes de prueba mal clasificadas (los dos errores de mayor confianza de cada clase real)](modulo2_conduccion/figures/transfer_mal_clasificadas.png){#fig-m2-errores}

Nota. Imágenes de @afridi2024; clasificación propia. Evidencia: `modulo2_conduccion/results/transfer_mal_clasificadas.csv`.

Tabla: Los diez errores de prueba y su explicación {#tbl-m2-errores}

| # | Clase real | Predicción | Conf. | Explicación |
|---:|---|---|---:|---|
| 1 | Conducción segura | Otras actividades | 0,93 | Se toca la nariz con un dedo. La mano en la cara es típica de otras actividades; la etiqueta «segura» es discutible. |
| 2 | Conducción segura | Otras actividades | 0,85 | Manos en el volante, pero con la boca abierta y la cabeza algo girada, como si hablara con un acompañante. Postura ambigua. |
| 3 | Giro | Otras actividades | 0,60 | Cabina de bus de Bangladesh, poco representada; volante horizontal y conductor mirando hacia arriba. Cambio de escena; el modelo duda. |
| 4 | Giro | Otras actividades | 0,57 | Mirada lateral sin giro visible del volante, más propia de una distracción. Comparte automóvil y fondo con un acierto de otras actividades, pero Grad-CAM muestra que el modelo se fija en la cabeza, no en el fondo. |
| 5 | Escribir (teléfono) | Otras actividades | 0,67 | Teléfono pequeño, junto al volante y en parte oculto por la mano. |
| 6 | Escribir (teléfono) | Otras actividades | 0,62 | Teléfono visible frente al pecho, pero con el brazo levantado en una postura parecida a otros gestos. El modelo duda. |
| 7 | Hablar (teléfono) | Otras actividades | 0,96 | Sostiene el teléfono frente a la cara mirándolo, no junto a la oreja: la postura corresponde más a escribir o al altavoz. Etiqueta discutible. |
| 8 | Hablar (teléfono) | Escribir (teléfono) | 0,75 | Teléfono claramente en la oreja; la otra mano está en la parte baja del volante, donde suele estar el teléfono al escribir. Error del modelo pese a una señal clara. |
| 9 | Otras actividades | Hablar (teléfono) | 0,92 | Bebe de un vaso junto a la boca: la mano y el objeto junto a la cara se confunden con el teléfono en la oreja. |
| 10 | Otras actividades | Hablar (teléfono) | 0,90 | Fotograma casi idéntico al anterior; mismo error. |

Nota. Elaboración propia a partir de la revisión visual de las imágenes de la @fig-m2-errores. Evidencia: `modulo2_conduccion/results/transfer_mal_clasificadas.csv`.

Los errores siguen el mismo patrón de la matriz de confusión. En siete de los diez la predicción es «otras actividades», lo que confirma su papel de clase comodín. Los dos errores de otras actividades se confunden con hablar por teléfono con mucha confianza (0,92 y 0,90): la conductora bebe de un vaso que sostiene junto a la boca, un gesto que el modelo interpreta como el teléfono en la oreja. Los dos errores de giro tienen la confianza más baja del grupo (0,60 y 0,57): el modelo no está seguro, a diferencia de los errores de conducción segura (0,93 y 0,85) y de hablar por teléfono (0,96), en los que se equivoca con mucha seguridad. Los errores muy confiados son los más preocupantes para una aplicación real, porque ningún umbral razonable los filtra; algunos pueden deberse también a etiquetas dudosas en el conjunto original, que se anotó a mano a partir de una sola fotografía.

Al observar las imágenes (@tbl-m2-errores), los errores se agrupan en cuatro tipos:

* **Mano u objeto junto a la cara (errores 1, 9 y 10).** Tocarse la cara o beber de un vaso pone la mano en la misma zona que el teléfono al hablar. El modelo asocia ese gesto con otras actividades o con hablar por teléfono, lo que confirma la hipótesis planteada en el análisis descriptivo y explica la confusión entre esas clases en la matriz de confusión.
* **Teléfono poco visible o en una posición atípica (errores 5 a 8).** Cuando el teléfono es pequeño, queda en parte oculto por la mano o se sostiene frente a la cara en lugar de junto a la oreja, la señal principal de la clase se debilita. En el error 7 la propia etiqueta es discutible, porque la postura corresponde más a escribir.
* **Escenas poco representadas (errores 3 y 4).** Ambas fotos provienen de las cabinas capturadas en Bangladesh, un bus y un automóvil, distintas de la escena lateral que domina el conjunto. El modelo duda (0,60 y 0,57). En el error 4 el automóvil y el fondo coinciden con los de un acierto de otras actividades, pero el análisis de Grad-CAM (@sec-m2-interpretabilidad) muestra que el modelo se fija en la cabeza del conductor y no en el fondo: el error se explica mejor por la mirada lateral, más propia de una distracción que de un giro.
* **Postura ambigua o etiqueta discutible (errores 1, 2 y 7).** Una sola fotografía no siempre basta para decidir la conducta: alguien que habla con un acompañante o se toca la nariz con las manos cerca del volante puede etiquetarse de formas distintas.

No se observaron errores asociados a contraluz u oscuridad en esta muestra. Hay que tener en cuenta que los errores 9 y 10 son fotogramas casi idénticos de una misma escena, al igual que los dos aciertos de conducción segura: la muestra contiene en la práctica menos situaciones distintas de las que sugiere su tamaño. Esto es coherente con la partición de la @sec-m2-particion, que agrupa las imágenes casi idénticas y las asigna juntas a una misma partición.

## Interpretabilidad {#sec-m2-interpretabilidad}

Una exactitud alta no garantiza que el modelo haya aprendido lo correcto. Un clasificador podría acertar apoyándose en pistas que no tienen que ver con la conducta, por ejemplo el tipo de cabina, una ventana brillante o la posición de la cámara, si esas pistas aparecen con más frecuencia en unas clases que en otras. En la operación real esas pistas cambiarían y el modelo fallaría. Por eso esta sección verifica en qué regiones de la imagen se apoya el modelo para decidir, y responde a la pregunta central: ¿mira al conductor y al teléfono, o al fondo del vehículo?

### Método: Grad-CAM {#sec-m2-gradcam}

Se usó Grad-CAM (*Gradient-weighted Class Activation Mapping*; @selvaraju2017). La idea es sencilla: la última capa convolucional de la red conserva la información espacial de la imagen en un conjunto de mapas de activación, y cada mapa responde a un patrón visual distinto. Grad-CAM mide cuánto contribuye cada mapa a la puntuación de una clase, mediante el gradiente de esa puntuación respecto al mapa, y suma los mapas ponderados por esa importancia. El resultado es un mapa de calor que resalta las zonas de la imagen que más empujan la decisión hacia esa clase. Su definición formal está en la @sec-m2-fund-interpretabilidad.

Se eligió Grad-CAM frente a otras alternativas por cuatro razones:

* **Es específico de la clase.** Explica por qué el modelo eligió una clase concreta, a diferencia de los mapas de activación genéricos, que muestran lo que llama la atención de la red sin importar la decisión.
* **No requiere modificar ni reentrenar el modelo.** Funciona con cualquier red convolucional ya entrenada, a diferencia de CAM original [@zhou2016], que exige una arquitectura particular.
* **Es estable y fácil de leer.** Produce regiones suaves, a diferencia de los mapas de gradientes píxel a píxel, que suelen verse ruidosos.
* **Es barato.** Necesita una sola pasada hacia adelante y una hacia atrás, de modo que puede calcularse en tiempo real; por eso la aplicación web lo muestra para cada imagen que sube el usuario. Métodos basados en perturbaciones, como LIME [@ribeiro2016] o la oclusión [@zeiler2014], requieren cientos de evaluaciones por imagen.

**Implementación en el modelo elegido.** En la MobileNetV3-Small ajustada, Grad-CAM se calcula sobre la última capa convolucional, `features.12`: una convolución 1 × 1 con normalización por lotes y activación Hardswish que produce 576 mapas de 7 × 7 para una entrada de 224 × 224. Para cada imagen se toma la puntuación de la clase predicha antes del softmax, se calculan sus gradientes respecto a esos 576 mapas, se promedian espacialmente para obtener los pesos $\alpha_k$, se combinan los mapas y se aplica ReLU para conservar solo la evidencia a favor de la clase. El mapa de 7 × 7 se amplía por interpolación bilineal a 224 × 224, se normaliza al intervalo $[0, 1]$ y se superpone a la imagen con una escala de color en la que el rojo indica la mayor contribución. El modelo, y por tanto el mapa, solo ve el recorte cuadrado central de cada imagen, igual que en la evaluación.

### Validez del método: prueba de aleatorización {#sec-m2-aleatorizacion}

Un mapa de calor convincente no prueba por sí solo que explique al modelo. @adebayo2018 mostraron que algunos métodos de explicación producen mapas casi idénticos aunque la red tenga pesos aleatorios: en esos casos el mapa refleja los bordes y contrastes de la imagen, no lo que el modelo aprendió. Para descartarlo, se aplicó su prueba de aleatorización: se calcularon los mapas de Grad-CAM de 20 imágenes de prueba con el modelo entrenado y con la misma arquitectura con todos sus pesos reiniciados al azar, y se midió la correlación de Pearson entre ambos mapas en cada imagen.

La correlación promedio fue de −0,14: los mapas del modelo entrenado no se parecen a los del modelo aleatorio, e incluso tienden levemente a lo opuesto. Si Grad-CAM solo reflejara la estructura de la imagen, la correlación sería alta. El resultado indica, por tanto, que los mapas dependen de lo que la red aprendió durante el entrenamiento y que pueden usarse para analizar en qué se apoya el modelo.

### ¿Mira al conductor y al teléfono, o al fondo? {#sec-m2-mira}

El análisis se hace sobre las mismas 20 imágenes de la @sec-m2-ejemplos (10 aciertos y 10 errores), para poder relacionar cada explicación con su clasificación, y sobre un mapa promedio por clase predicha, que resume hasta 40 imágenes de prueba por clase y permite ver patrones generales más allá de los casos individuales.

![Grad-CAM sobre los diez aciertos. El rojo indica las regiones que más contribuyen a la clase predicha](modulo2_conduccion/figures/transfer_bien_gradcam.png){#fig-m2-gradcam-aciertos}

Nota. Elaboración propia sobre las imágenes de la @fig-m2-aciertos, con el método de @selvaraju2017.

En los aciertos (@fig-m2-gradcam-aciertos), el modelo se apoya en las partes de la escena que definen cada conducta. En las dos imágenes de escribir en el teléfono, la máxima activación cae exactamente sobre el teléfono en la mano. En hablar por teléfono se concentra en la cara y la oreja, donde está el teléfono. En conducción segura, la evidencia está en los brazos extendidos y las manos sobre el volante. En los giros, el modelo se fija en el brazo y el centro del volante cuando la cabeza no se ve, y en el torso rotado del conductor en el otro caso. En el acierto de otras actividades con mayor confianza (0,83), la activación cubre la mano que frota los ojos y el antebrazo. En 9 de los 10 mapas la zona de mayor activación está sobre el conductor. La excepción es el acierto de otras actividades tomado en Bangladesh (0,58): la activación es difusa sobre el torso y alcanza su máximo en el borde izquierdo de la imagen, sobre el asiento, lo que es coherente con la baja confianza de esa predicción.

![Grad-CAM sobre los diez errores](modulo2_conduccion/figures/transfer_mal_gradcam.png){#fig-m2-gradcam-errores}

Nota. Elaboración propia sobre las imágenes de la @fig-m2-errores, con el método de @selvaraju2017.

En los errores (@fig-m2-gradcam-errores), el modelo casi nunca mira al fondo: en los diez casos la activación principal está sobre el conductor. Los errores se explican mejor por qué parte del conductor mira y cómo interpreta lo que ve, y se distinguen tres situaciones:

* **Mira el lugar correcto, pero el gesto es ambiguo (errores 1, 2, 7, 9 y 10).** En el error 1 la activación cae sobre el dedo en la nariz; en el 2, sobre la cabeza del conductor que parece hablar; en el 7, sobre la mano que sostiene el teléfono frente a la cara; y en el 9 y el 10, sobre el vaso junto a la boca. El modelo localiza bien el gesto, pero lo asigna a otra clase, lo que confirma que estos errores provienen de la ambigüedad del gesto o de la etiqueta, más que de una atención mal dirigida. En el 9 y el 10 aparece además una franja secundaria sobre el tablero, un elemento del fondo.
* **Mira una parte del conductor que no es la decisiva (errores 5, 6 y 8).** En el error 5 la activación se concentra en la cara y no en el teléfono, que está pequeño junto al volante; en el 6 se reparte entre la cabeza, el torso y la mano. El caso más claro es el error 8: el teléfono está en la oreja, pero la activación cae sobre la mano apoyada en la parte baja del volante, la posición típica del teléfono al escribir, y por eso el modelo predice «escribir».
* **Escenas poco representadas, con atención difusa o centrada en la mirada (errores 3 y 4).** En el bus de Bangladesh (error 3) la activación se dispersa por todo el torso, los brazos y el volante, sin una región dominante, coherente con la baja confianza (0,60). En el error 4, aunque el automóvil y el fondo coinciden con los de un acierto de otras actividades, la activación cae sobre la cabeza del conductor y no sobre el fondo: el modelo interpreta la mirada lateral como una distracción, no como parte del giro.

![Mapa Grad-CAM promedio por clase predicha (hasta 40 imágenes de prueba por clase)](modulo2_conduccion/figures/transfer_gradcam_promedio.png){#fig-m2-gradcam-promedio}

Nota. Elaboración propia con el método de @selvaraju2017 sobre imágenes de prueba de @afridi2024.

Los mapas promedio (@fig-m2-gradcam-promedio) confirman, con 40 imágenes por clase, lo observado en los casos individuales: cada clase concentra la activación en una zona distinta y coherente con su conducta, y ninguna se apoya en una región fija común a todas. Como en la mayoría de las imágenes la cámara está a un lado del conductor, con el volante a la derecha y la cabeza en la parte superior izquierda, cada zona del promedio corresponde a una parte del cuerpo:

* **Conducción segura:** una franja horizontal a media altura, desde el centro hasta el borde derecho, que coincide con los brazos extendidos y las manos sobre el volante.
* **Giro:** una banda vertical en el centro y la parte inferior, que corresponde al torso rotado y a los brazos que cruzan el volante, el mismo patrón que se observó en los aciertos individuales.
* **Escribir en el teléfono:** un foco intenso a media altura en el lado derecho, donde suele estar la mano que sostiene el teléfono, a la altura del pecho o junto al volante.
* **Hablar por teléfono:** dos focos en la parte superior central, a la altura de la cabeza y la oreja, donde se sostiene el teléfono.
* **Otras actividades:** un foco en la parte superior izquierda, la zona de la cabeza y la cara, y focos más débiles en el centro y a la derecha. Es el mapa más difuso y de menor intensidad, coherente con que la clase reúne conductas distintas (beber, frotarse los ojos, voltearse) y con su papel de clase comodín en la matriz de confusión.

Que los cinco patrones sean distintos entre sí indica que el modelo no se apoya en el encuadre ni en una zona fija del fondo, sino en la región del conductor que caracteriza cada conducta. Dos precisiones limitan esta lectura. Primero, el promedio mezcla imágenes con encuadres y posiciones del conductor diferentes, por lo que las zonas aparecen suavizadas y con intensidades moderadas. Segundo, la correspondencia entre zonas y partes del cuerpo es válida para el encuadre lateral que domina el conjunto: en las cabinas con otra posición de cámara, como las capturadas en Bangladesh, las mismas conductas aparecerían en otras zonas de la imagen.

**Conclusión.** El modelo mira al conductor y, cuando está visible, al teléfono. En 19 de los 20 mapas analizados la máxima activación cae sobre el conductor (manos, brazos, cara o el objeto que sostiene), y en las clases de teléfono se concentra precisamente sobre el teléfono. El fondo solo aparece como evidencia secundaria (la franja del tablero en los errores 9 y 10) o en una imagen de baja confianza (el acierto tomado en Bangladesh). Los errores no se deben, en general, a que el modelo mire el lugar equivocado, sino a que interpreta mal gestos ambiguos: una mano o un objeto junto a la cara, o un teléfono pequeño o mal ubicado. Dos señales piden cautela para la generalización a una flota colombiana. Primero, la atención es más difusa y la confianza menor en las cabinas de Bangladesh, las menos representadas. Segundo, el modelo usa la posición de las manos como indicio de la conducta (error 8), y esa posición puede cambiar en vehículos con otra disposición del puesto de conducción.

### Limitaciones del análisis {#sec-m2-limitaciones-gradcam}

El análisis tiene cuatro limitaciones que conviene tener presentes al leer los mapas:

* **Resolución gruesa.** La última capa de MobileNetV3-Small tiene una resolución de 7 × 7, de modo que cada celda del mapa original cubre unos 32 × 32 píxeles de la imagen. Grad-CAM puede indicar que el modelo mira la zona de la mano y el teléfono, pero no distinguir con precisión entre la mano y el teléfono.
* **Indica dónde, no qué.** El mapa señala la región que influye en la decisión, pero no qué característica de esa región usa el modelo (forma, color o textura).
* **Solo explica la clase predicha.** En los errores, el mapa muestra por qué el modelo eligió la clase equivocada. La función `gradcam` del módulo de inferencia permite además calcular el mapa para la clase real, lo que serviría para comparar ambas explicaciones en estudios posteriores.
* **Evaluación cualitativa.** La pregunta se responde mirando los mapas de 20 imágenes y los promedios por clase. Una verificación cuantitativa consistiría en anotar a mano una caja alrededor del conductor en unas 40 imágenes de prueba y medir qué fracción del mapa cae dentro de ella frente al área que ocupa la caja; un cociente mayor que 1 indicaría que el modelo concentra la evidencia en el conductor más de lo que se esperaría por azar. El código del proyecto ya incluye esta medición, pero las cajas no se anotaron por limitaciones de tiempo, de modo que queda como trabajo futuro.

## Preguntas de negocio {#sec-m2-negocio}

### Política de alertas {#sec-m2-alertas}

**Agrupación de las clases.** Las cinco clases se agrupan en dos decisiones. *Sin alerta:* conducción segura y giro. *Con alerta:* escribir en el teléfono, hablar por teléfono y otras actividades. Conducir con seguridad y girar son parte normal de la conducción: al girar, el conductor mira hacia los lados porque la maniobra lo exige, y alertar en ese momento generaría falsas alarmas constantes que harían que los conductores dejaran de prestar atención al sistema. Escribir o hablar por teléfono y las otras actividades (beber, voltearse hacia atrás o la somnolencia) quitan la vista, las manos o la atención de la vía, y por eso deben disparar la alerta. Esta agrupación tiene una ventaja adicional: los errores del modelo dentro del grupo con alerta, como confundir hablar con escribir, no cambian la decisión (104 de los 351 errores de la @sec-m2-confusion son de este tipo).

**Puntaje y regla de decisión.** Para cada imagen, el puntaje de alerta es la probabilidad total que el modelo asigna al grupo con alerta:

$$s(x) = P(\text{escribir} \mid x) + P(\text{hablar} \mid x) + P(\text{otras} \mid x), \qquad \text{alerta si } s(x) \ge \tau.$$

Usar la suma, y no solo la clase más probable, aprovecha toda la información del modelo: una imagen con un 40 % de probabilidad de escribir y un 30 % de otras actividades tiene un 70 % de probabilidad de distracción, aunque ninguna clase de distracción por sí sola sea mayoritaria. El umbral $\tau$ controla el equilibrio entre los dos errores: si baja, se detectan más distracciones pero aumentan las falsas alarmas, y si sube ocurre lo contrario.

**Errores según el umbral.** La @tbl-m2-umbrales y la @fig-m2-umbral muestran ese equilibrio en el conjunto de prueba, que tiene 599 imágenes sin distracción y 870 con distracción. Una *falsa alarma* es una imagen sin distracción que dispara la alerta; una *distracción no detectada* es una imagen con distracción que no la dispara.

Tabla: Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes de prueba según el umbral τ {#tbl-m2-umbrales}

| Umbral $\tau$ | Falsas alarmas | No detectadas | Sensibilidad | Precisión |
|---|---:|---:|---:|---:|
| 0,20 | 273,7 | 3,4 | 0,994 | 0,683 |
| 0,30 | 217,8 | 7,5 | 0,987 | 0,729 |
| **0,41 (elegido)** | **153,8** | **24,5** | **0,959** | **0,787** |
| 0,50 | 97,3 | 53,1 | 0,910 | 0,847 |
| 0,60 | 66,0 | 93,9 | 0,841 | 0,883 |
| 0,70 | 38,1 | 143,0 | 0,759 | 0,922 |
| 0,80 | 20,4 | 198,1 | 0,666 | 0,951 |
| 0,90 | 4,8 | 264,1 | 0,554 | 0,986 |

Nota. Elaboración propia. La sensibilidad es la proporción de distracciones detectadas y la precisión, la proporción de alertas que corresponden a una distracción real. Evidencia: `modulo2_conduccion/results/transfer_umbrales_prueba.csv`.

![Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes de prueba según el umbral. La línea punteada marca el umbral elegido](modulo2_conduccion/figures/transfer_umbral_alertas.png){#fig-m2-umbral}

Nota. Elaboración propia. Evidencia: `modulo2_conduccion/results/transfer_umbrales_prueba.csv` y `configs/alertas.yaml`.

La @fig-m2-umbral muestra que las dos curvas se comportan de forma muy distinta. Las falsas alarmas parten de ≈ 408 por cada 1.000 imágenes con un umbral cercano a cero, el máximo posible, porque en ese punto todas las imágenes sin distracción disparan la alerta. A partir de ahí descienden de forma gradual y casi lineal hasta ≈ 100 en $\tau = 0{,}50$, se aplanan después y prácticamente desaparecen a partir de $\tau \approx 0{,}90$. Las distracciones no detectadas, en cambio, se mantienen casi en cero en un rango amplio de umbrales (menos de 11 por cada 1.000 hasta $\tau = 0{,}35$). Desde allí crecen de forma sostenida, y por encima de $\tau \approx 0{,}90$ se disparan hasta ≈ 530, cerca del máximo posible de ≈ 592, que corresponde a no detectar ninguna distracción.

Esta asimetría tiene una lectura clara. Cuando hay una distracción real, el modelo casi nunca le asigna una probabilidad de alerta baja; por eso las distracciones no detectadas apenas aumentan en los umbrales bajos. En cambio, muchas imágenes sin distracción reciben una probabilidad de alerta intermedia, sobre todo por la confusión de conducción segura con otras actividades señalada en la @sec-m2-confusion, y por eso las falsas alarmas solo bajan de forma lenta a medida que sube el umbral.

Las dos curvas se cruzan alrededor de $\tau \approx 0{,}56$, con unos 78 errores de cada tipo por cada 1.000 imágenes. Ese punto iguala el número de errores, no su costo: como una distracción no detectada se considera tres veces más grave, el umbral óptimo queda a la izquierda del cruce. El umbral elegido, $\tau = 0{,}41$, se ubica justo donde las distracciones no detectadas empiezan a crecer: entre $\tau = 0{,}35$ y $\tau = 0{,}45$ pasan de 10,9 a 36,8 por cada 1.000 imágenes, mientras las falsas alarmas bajan de 191,3 a 121,9. En 0,41 el sistema mantiene las distracciones no detectadas en 24,5 por cada 1.000 y reduce las falsas alarmas a 153,8, un punto de equilibrio coherente con la relación de costo 3:1.

**Elección del umbral según el costo.** Los dos errores no cuestan lo mismo. Una distracción no detectada deja pasar un riesgo que puede terminar en un accidente, con daños a personas; una falsa alarma molesta al conductor y, si se repite, erosiona su confianza en el sistema. Se asumió que una distracción no detectada cuesta tres veces más que una falsa alarma (3:1), y se eligió el umbral que minimiza el costo total $3 \cdot (\text{no detectadas}) + 1 \cdot (\text{falsas alarmas})$. Para no ajustar la decisión con los datos con que se evalúa, el umbral se buscó en el conjunto de validación, en pasos de 0,01, y los resultados se reportan en prueba.

El umbral elegido es $\tau = 0{,}41$. Con él, en prueba se detecta el 95,9 % de las distracciones y se pierden solo 24,5 por cada 1.000 imágenes, a cambio de 153,8 falsas alarmas por cada 1.000. Frente al umbral neutro de 0,50, bajar a 0,41 evita 28,6 distracciones no detectadas por cada 1.000 imágenes y añade 56,5 falsas alarmas: con una relación de costo 3:1, el intercambio vale la pena.

**Sensibilidad a la relación de costo.** La relación 3:1 es un supuesto de negocio que la empresa debe validar. Para ver cuánto depende de ella la decisión, se recalculó el umbral óptimo sobre la curva de prueba, con pasos de 0,05 y a modo ilustrativo: con una relación 1:1 el óptimo está en 0,50; con 2:1, en 0,45; con 3:1 y 5:1, en 0,35, y con 10:1, en 0,30. La decisión es razonablemente estable: para cualquier relación entre 2:1 y 5:1 el umbral queda entre 0,35 y 0,45. Solo cambia de forma marcada si la empresa considera los dos errores igual de graves.

**Lo que el umbral no resuelve.** El 37,7 % de las imágenes sin distracción del conjunto de prueba dispara una falsa alarma con $\tau = 0{,}41$, y casi todas provienen de un mismo error del modelo: conducción segura clasificada como otras actividades (@sec-m2-confusion). Además, en el conjunto de datos el 59 % de las imágenes muestra una distracción, mientras que en la operación real la mayor parte del tiempo se conduce bien. Si, por ejemplo, solo el 10 % de las imágenes reales mostrara una distracción, con la misma sensibilidad y la misma tasa de falsas alarmas habría unas 340 falsas alarmas por cada 1.000 imágenes y solo el 22 % de las alertas sería correcta (este efecto se analiza en la @sec-m2-generalizacion). Por eso se recomiendan tres medidas complementarias al umbral:

1. **Filtro temporal.** Aplicar la regla del caso de uso: alertar solo si hay distracción en al menos 3 de las últimas 5 observaciones. Los errores aislados de una imagen no disparan la alerta, aunque los errores sistemáticos, como una postura que el modelo siempre confunde, no se eliminan así.
2. **Umbrales diferenciados por tipo de distracción.** Las clases de teléfono tienen una precisión de 0,89 y 0,90, mientras que otras actividades tiene solo 0,44. Una alerta inmediata cuando el puntaje de las dos clases de teléfono supere el umbral, y una alerta más exigente (umbral más alto o mayor persistencia en el tiempo) cuando la evidencia provenga sobre todo de otras actividades, reduciría las falsas alarmas sin perder las distracciones más claras.
3. **Recalibración en el piloto.** Volver a elegir el umbral con datos de la flota, durante la prueba en modo sombra, con la frecuencia real de distracciones.

### Generalización a una flota colombiana {#sec-m2-generalizacion}

La ubicación del volante y la posición de la cámara pueden cambiar la orientación de manos y rostros respecto a las capturas de Dhaka. Una cámara fija o infrarroja puede producir una distribución distinta de iluminación y textura que la de los celulares usados en el conjunto. Las cabinas, vibraciones, uniformes y condiciones de tráfico también pueden cambiar el encuadre y los gestos. Esperamos que los teléfonos parcialmente ocultos y la baja iluminación reduzcan la sensibilidad y que una cámara mejor situada pueda recuperar parte de esa pérdida. Estas hipótesis requieren medición local.

Con una sensibilidad hipotética del 80 % y una tasa de falsas alarmas del 5 % entre observaciones sin distracción, una prevalencia del 20 % produciría 160 alertas correctas y 40 falsas por cada 1.000 imágenes (80 % de precisión). Con una prevalencia del 2 %, las mismas tasas producirían 16 alertas correctas y 49 falsas (24,6 % de precisión).

Proponemos un piloto en modo sombra, con registro de predicciones sin emitir avisos al conductor. Se etiquetaría una muestra local de conductores, vehículos, rutas, turnos y condiciones de iluminación. Se reportarían sensibilidad, precisión, errores por cada 1.000 imágenes y falsas alarmas por hora de conducción, además de la latencia y el desempeño de la regla de tres de cinco a nivel de evento. Se ajustaría el umbral con un conjunto local de validación y se mediría el resultado en una prueba separada por conductor y vehículo. Tras la puesta en marcha, se monitorearían cambios en la tasa de alertas y en el desempeño por ruta, turno y tipo de cámara.

### Medidas preventivas {#sec-m2-prevencion}

La alerta reacciona a una distracción que ya está ocurriendo. Las medidas preventivas buscan que ocurra menos, y se proponen a partir de dos fuentes: las conductas más representadas en el conjunto y los errores del modelo. Conviene aclarar que la composición del conjunto refleja cómo lo construyeron los autores y no necesariamente la frecuencia real de cada conducta en la carretera; aun así, indica qué conductas fueron lo bastante comunes para fotografiarlas en abundancia.

1. **Reducir el uso del teléfono al conducir.** Escribir y hablar por teléfono suman el 42 % de las imágenes del conjunto y son, además, las distracciones que el modelo reconoce con más precisión (0,89 y 0,90). Se recomienda: un soporte fijo para el teléfono fuera del alcance de la mano y un sistema de manos libres en todos los vehículos; activar de forma automática un modo de conducción que bloquee las notificaciones mientras el vehículo está en movimiento; y que el centro de operaciones se comunique con los conductores por radio o solo durante las paradas, para que el propio trabajo no los obligue a usar el teléfono.
2. **Gestionar la fatiga.** Otras actividades incluye la somnolencia, y es precisamente la clase que el modelo confunde con más frecuencia con la conducción segura: un conductor somnoliento puede parecer atento en una sola fotografía. Como el sistema no puede detectar la fatiga con fiabilidad, la prevención es más importante que la alerta: planificar turnos con pausas obligatorias en los trayectos largos, limitar las horas de conducción continua, rotar a los conductores en las rutas nocturnas y registrar el inicio y el fin de cada jornada para detectar excesos.
3. **Quitarle al conductor las tareas que lo obligan a voltearse.** En los buses intermunicipales, voltearse hacia atrás suele deberse a atender pasajeros, cobrar pasajes o acomodar equipaje. Se recomienda que el cobro y la atención se hagan en la terminal, con un auxiliar o con medios de pago que no requieran al conductor, y establecer que las consultas de los pasajeros se atiendan solo con el vehículo detenido.
4. **Instalar bien la cámara.** Varios errores del modelo se relacionan con lo que la cámara alcanza a ver: manos fuera de cuadro, gestos junto a la cara confundidos con hablar por teléfono, contraluz. Se recomienda una ubicación que muestre el rostro, ambas manos y el regazo, una cámara infrarroja para la noche, revisiones periódicas de la limpieza y la posición de la lente, y que el sistema avise al centro de operaciones cuando la cámara esté tapada o la imagen sea inutilizable, como ya prevé el caso de uso.
5. **Usar los datos del sistema para formar, no solo para sancionar.** Con los eventos registrados, el centro de operaciones puede elaborar reportes agregados por ruta, franja horaria y tipo de vehículo para identificar dónde y cuándo se concentran las distracciones, y usar ejemplos reales (anonimizados) en las capacitaciones. Como el modelo comete falsas alarmas, sobre todo al confundir conducción segura con otras actividades, ninguna medida disciplinaria debería basarse solo en la alerta automática: se recomienda una revisión humana de los eventos repetidos y un esquema de incentivos que reconozca a los conductores con buen desempeño, para que el sistema se perciba como un apoyo y no como una vigilancia punitiva.

## Discusión: ¿qué aportó la red neuronal frente al modelo de referencia? {#sec-m2-discusion}

La red neuronal con mejor desempeño, la MobileNetV3-Small con ajuste fino, se compara aquí con la regresión logística multinomial sobre las características de la misma red congelada. Ambos modelos usan la misma partición sin fuga, de modo que las diferencias se deben al modelo y no a los datos. La red convolucional entrenada desde cero se incluye como segundo punto de comparación.

**Métricas.** El ajuste fino mejora a la referencia en todas las métricas. En prueba alcanza un F1 macro medio de $0{,}745$ frente a $0{,}674$ ($+0{,}071$) y una exactitud media de $0{,}747$ frente a $0{,}661$; en el modelo guardado, los errores bajan de 498 a 351, un 30 % menos. La mejora alcanza a las cinco clases, pero es mayor justo donde la referencia fallaba: conducción segura ($+0{,}131$ de F1) y hablar por teléfono ($+0{,}126$). La razón es que, al ajustar sus capas convolucionales, la red aprende a reconocer el teléfono y la postura del conductor, algo que las características genéricas de ImageNet congeladas no capturaban. La mejora tiene un límite claro: «otras actividades» sigue siendo la clase más débil (F1 de $0{,}507$), porque reúne conductas muy distintas y el modelo la usa como clase comodín. La red entrenada desde cero, en cambio, no supera a la referencia: su F1 medio es de $0{,}626$, y de $0{,}669$ sin la semilla que no logró aprender. Con unas 5.000 imágenes de entrenamiento, el aporte de la red neuronal viene de *ajustar* una red preentrenada, no de entrenar una arquitectura propia.

**Variabilidad entre semillas.** La regresión logística es determinista y no varía con la semilla. El ajuste fino varía muy poco: desviación de $0{,}013$ en el F1 macro de prueba, y su peor semilla ($0{,}716$) supera a la referencia, de modo que la ventaja no depende de una inicialización afortunada. La red propia es inestable (desviación de $0{,}139$), porque una de sus diez semillas no aprendió. Para el negocio, esto significa que el ajuste fino se puede reentrenar con confianza cuando lleguen datos nuevos, mientras que la red propia exigiría entrenar varias veces y validar cada resultado.

**Costo de cómputo.** La referencia es mucho más barata: tiene 2.885 parámetros entrenables y todo su experimento tomó menos de tres minutos en una CPU. El ajuste fino entrena 1.522.981 parámetros y necesitó una GPU: unos 43 minutos de búsqueda y 63 minutos para las 10 semillas en una NVIDIA T4. Ese costo solo se paga al entrenar. En la operación, ambos modelos pasan cada imagen por la misma MobileNetV3-Small, y el ajuste fino tarda 12,1 ms por imagen en CPU en el percentil 95, muy por debajo del presupuesto de 200 ms del caso de uso, con un archivo de 5,94 MB. El costo adicional de la red neuronal es, por tanto, de entrenamiento y no de operación, y se justifica por la mejora obtenida.

**Interpretabilidad.** La regresión logística permite leer sus coeficientes, pero estos se refieren a 576 características abstractas de una red congelada, no a regiones de la imagen, así que no responden si el modelo mira al conductor o al fondo. La red con ajuste fino sí permite responderlo con Grad-CAM: en 19 de los 20 mapas analizados la máxima activación cae sobre el conductor, y en las clases de teléfono, sobre el propio teléfono. La prueba de aleatorización (correlación de $-0{,}14$ con un modelo de pesos aleatorios) indica que esos mapas reflejan lo aprendido. La interpretabilidad aportó además evidencia concreta: descartó la hipótesis de que el modelo usara el fondo en uno de sus errores, y mostró que los errores vienen de gestos ambiguos, no de una atención mal dirigida. Para la empresa, poder mostrar al conductor o al supervisor *por qué* se generó una alerta facilita la confianza en el sistema y la revisión de los casos dudosos.

**Consecuencias para el negocio.** Con la clase más probable como decisión, el ajuste fino produce menos falsas alarmas que la referencia (140 frente a 203 en el conjunto de prueba), aunque deja pasar algunas distracciones más (98 frente a 74). La política de alertas aprovecha mejor sus probabilidades: con el umbral de $0{,}41$, elegido en validación con un costo de 3 a 1, detecta el 95,9 % de las distracciones con 24,5 no detectadas y 153,8 falsas alarmas por cada 1.000 imágenes. La red neuronal ofrece, por tanto, un sistema más preciso, estable, rápido e interpretable. Pero no está lista para operar sin ajustes: el 37,7 % de las imágenes sin distracción todavía dispara una falsa alarma, y en la operación real, donde las distracciones son menos frecuentes que en el conjunto, esa proporción pesaría más. Por eso se recomienda un filtro temporal, umbrales diferenciados por tipo de distracción y un piloto en modo sombra con datos de la flota antes de su implementación.

### Aprendizajes del proceso de modelamiento {#sec-m2-aprendizajes}

* **Los duplicados se esconden en cadenas.** La primera agrupación por similitud unió 6.624 de las 7.276 imágenes en un solo grupo al encadenar coincidencias débiles, y dejó una partición inutilizable. *Aprendizaje:* revisar siempre la distribución del tamaño de los grupos y exigir una segunda prueba de similitud antes de confiar en una partición.
* **El conjunto mezcla escenas muy distintas.** Al revisar los ejemplos se observaron dos tipos de imágenes: la mayoría, tomadas con una cámara lateral fija en automóviles, y una minoría capturada con celular en cabinas de Bangladesh, donde el modelo duda más. *Aprendizaje:* mirar las imágenes, y no solo las métricas, revela de dónde vienen los datos y anticipa los problemas de generalización.
* **Entrenar desde cero con pocos datos es inestable.** Una de las diez semillas de la red propia no aprendió (F1 de $0{,}235$). *Aprendizaje:* reportar todas las semillas, sin descartar las malas, y preferir el ajuste fino cuando los datos son pocos.
* **El cómputo disponible condiciona el diseño.** La GPU gratuita de Colab obligó a reducir la búsqueda a 10 y 8 configuraciones y la configuración final a 10 semillas por red, en lugar de 30; con tan pocas configuraciones, la búsqueda del ajuste fino quedó en la fase aleatoria del muestreador. *Aprendizaje:* declarar el presupuesto, usar el mismo número de semillas en los modelos que se comparan y diseñar los procesos para que se puedan reanudar si la sesión se interrumpe.
* **Una clase heterogénea se vuelve comodín.** «Otras actividades» concentra el 52 % de los errores del modelo. *Aprendizaje:* la definición de las clases condiciona el desempeño tanto como el modelo; en una versión futura conviene separar conductas como beber, voltearse o la somnolencia.
* **Una sola foto no siempre basta.** Varios errores corresponden a gestos ambiguos o a etiquetas discutibles, como tocarse la nariz o sostener el teléfono frente a la cara. *Aprendizaje:* en la operación conviene decidir con varias imágenes consecutivas y no con una sola.
* **El umbral no corrige un error del modelo.** Ajustar el umbral equilibra falsas alarmas y distracciones no detectadas, pero no elimina la confusión entre conducción segura y otras actividades. *Aprendizaje:* la política de decisión debe diseñarse junto con el análisis de errores, no después.
* **Las hipótesis deben verificarse.** La sospecha de que el modelo usaba el fondo en uno de sus errores fue descartada con Grad-CAM, y dos afirmaciones iniciales del informe sobre la regularización y el número de épocas se corrigieron al interpretar las figuras. *Aprendizaje:* cada conclusión debe apoyarse en una figura o un número del propio experimento.

## Fundamentación matemática {#sec-m2-fundamentacion}

### Convolución, pooling y normalización por lotes {#sec-m2-fund-cnn}

**Convolución.** Una capa convolucional desliza un filtro pequeño (un *kernel* $K$, de 3 × 3 en la red propia) sobre la imagen o sobre los mapas de la capa anterior, y en cada posición calcula una suma ponderada de los valores que cubre en todos los canales $c$:

$$(X * K)_{i,j} = \sum_{c} \sum_{u,v} X_{c,\,i+u,\,j+v}\, K_{c,u,v} + b, \qquad H_{\text{sal}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1,$$

donde $k$ es el tamaño del filtro, $p$ el relleno y $s$ el paso. Cada filtro aprende a detectar un patrón local (un borde, una textura, la forma de una mano) y lo busca en toda la imagen con los mismos pesos, lo que reduce enormemente el número de parámetros frente a una capa densa. En la red propia se usan filtros 3 × 3 con $p = 1$ y $s = 1$, de modo que la resolución se conserva; al apilar capas, cada neurona «ve» una región cada vez más grande de la imagen original.

**Pooling.** El *max pooling* 2 × 2 conserva el valor máximo de cada bloque de 2 × 2 y reduce a la mitad el alto y el ancho: resume la información y da cierta tolerancia a pequeños desplazamientos. Al final de la red, el *global average pooling* promedia cada mapa completo en un solo número:

$$\operatorname{MaxPool}(X)_{c,i,j} = \max_{(u,v) \in R_{i,j}} X_{c,u,v}, \qquad \operatorname{GAP}(X)_c = \frac{1}{HW} \sum_{i,j} X_{c,i,j}.$$

En la red propia, el GAP convierte los 128 mapas de 8 × 8 en un vector de 128 valores sin agregar parámetros, lo que ayuda a evitar el sobreajuste.

**Normalización por lotes.** Durante el entrenamiento, la distribución de las activaciones de cada capa cambia a medida que se actualizan las capas anteriores, lo que hace el aprendizaje lento e inestable. La normalización por lotes [@ioffe2015] estandariza cada canal con la media $\mu_B$ y la varianza $\sigma_B^2$ del lote, y luego permite a la red reescalarlo con dos parámetros aprendidos, $\gamma$ y $\beta$:

$$\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta.$$

En la inferencia no hay lote, así que se usan promedios móviles de $\mu$ y $\sigma^2$ acumulados durante el entrenamiento. Esta operación permite usar tasas de aprendizaje más altas y actúa como un regularizador leve; en la red propia aparece después de cada convolución, seguida de la activación ReLU, $\max(0, x)$.

### Softmax y entropía cruzada {#sec-m2-fund-softmax}

Para la imagen $i$, la red produce un *logit* $z_{ik}$ por clase. Softmax convierte estos valores en probabilidades. La etiqueta $y_{ik}$ vale uno para la clase observada y cero para las demás. Para observaciones independientes, la verosimilitud $\mathcal L(\theta)$ es el producto de las probabilidades asignadas a las etiquetas observadas. Maximizarla equivale a minimizar su logaritmo negativo medio, es decir, la entropía cruzada $L(\theta)$. El gradiente mostrado corresponde a la pérdida $L_i$ de una imagen antes del promedio.

$$p_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^{K} e^{z_{ij}}}, \qquad \mathcal L(\theta) = \prod_{i=1}^{N} \prod_{k=1}^{K} p_{ik}^{\,y_{ik}},$$

$$L(\theta) = -\frac{1}{N} \log \mathcal L(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log p_{ik}, \qquad \frac{\partial L_i}{\partial z_{ik}} = p_{ik} - y_{ik}.$$

Con *label smoothing* se sustituye $y_{ik}$ por $(1 - \varepsilon)\, y_{ik} + \varepsilon / K$, lo que asigna masa a todas las clases [@szegedy2016]. Los pesos por clase, cuando se activan, ponderan de forma inversa a su frecuencia en entrenamiento la contribución de la clase observada. La configuración seleccionada de MobileNetV3-Small usó $\varepsilon \approx 0{,}1213$ y dejó desactivada la ponderación por clase.

### Ajuste fino y aumento de datos {#sec-m2-fund-ajuste}

**Formulación del ajuste fino.** En lugar de empezar con pesos aleatorios, la red parte de los pesos $\theta_0$ aprendidos en ImageNet [@deng2009], que ya codifican rasgos visuales generales. La última capa se reemplaza por una nueva cabeza de 5 salidas, inicializada al azar, y todos los parámetros se ajustan minimizando la entropía cruzada esperada sobre las imágenes de entrenamiento y sobre sus transformaciones aleatorias $T$, con una penalización $\lambda$ sobre la magnitud de los pesos:

$$\theta^{*} = \arg\min_{\theta}\ \mathbb E_{(x,y)}\, \mathbb E_{T \sim \mathcal T}\, L\big(f_\theta(T(x)),\, y\big) + \lambda \lVert \theta \rVert^2, \qquad \theta_0 = \theta_{\text{ImageNet}}, \quad \eta_{\text{base}} = m\,\eta, \quad \eta_{\text{cabeza}} = \eta.$$

Las tasas discriminativas ($m = 0{,}098$ en el modelo elegido) hacen que la red base cambie unas diez veces más despacio que la cabeza: la cabeza nueva necesita aprender rápido, y la red base solo ajustarse un poco. La optimización usa AdamW [@loshchilov2019], que aplica el *weight decay* de forma separada del paso adaptativo, $\theta \leftarrow \theta - \eta \big( \hat m / (\sqrt{\hat v} + \epsilon) + \lambda \theta \big)$. La tasa crece linealmente durante la primera época (calentamiento) y luego decae siguiendo un coseno hasta cero [@loshchilov2017]:

$$\eta_t = \eta \cdot \min\!\left( \frac{t + 1}{W},\ \frac{1}{2} \left[ 1 + \cos\!\left( \pi\, \frac{t - W}{S - W} \right) \right] \right),$$

donde $t$ es el paso, $W$ el número de pasos de una época y $S$ el total de pasos. El suavizado de etiquetas reemplaza la etiqueta $y_k$ por $(1 - \varepsilon)\, y_k + \varepsilon / K$ ($\varepsilon \approx 0{,}12$ en el modelo elegido), de modo que la red no se vuelva demasiado confiada. Por último, la parada temprana conserva los pesos de la época con mejor F1 macro de validación.

**Transformaciones de aumento de datos.** Cada imagen de entrenamiento se transforma al azar cada vez que se usa, con la composición $T = T_{\text{borrado}} \circ T_{\text{color}} \circ T_{\text{rot}} \circ T_{\text{espejo}} \circ T_{\text{recorte}}$; el modelo elegido usó el nivel fuerte. Para la validación y la prueba no hay aumento: la imagen se redimensiona y se toma el recorte central.

* **Recorte aleatorio redimensionado** $T_{\text{recorte}}$: se toma una región con una fracción del área $a \sim U(0{,}6;\ 1)$ (nivel leve: 0,8) y una relación de aspecto entre 0,8 y 1,25, y se redimensiona a 224 × 224. Simula cambios de encuadre y de distancia de la cámara.
* **Espejo horizontal** $T_{\text{espejo}}(x)_{c,i,j} = x_{c,\,i,\,W-1-j}$, con probabilidad 0,5. Simula una cámara al otro lado del conductor; es coherente con el conjunto, que ya incluye versiones espejadas.
* **Rotación** $T_{\text{rot}} = R_\theta$ con $\theta \sim U(-15°, 15°)$ (nivel leve: ±7°). Simula una cámara ligeramente inclinada.
* **Variación de color** $T_{\text{color}}$: brillo, contraste y saturación multiplicados por factores en $[0{,}6;\ 1{,}4]$, $[0{,}6;\ 1{,}4]$ y $[0{,}7;\ 1{,}3]$, y un desplazamiento de tono de hasta ±0,05 (nivel leve: ±20 %, ±20 % y ±10 %, sin tono). Simula cambios de iluminación y de cámara.
* **Borrado aleatorio** $T_{\text{borrado}}$ (solo en el nivel fuerte) [@zhong2020]: con probabilidad 0,25 se reemplaza un rectángulo que cubre entre el 2 % y el 12 % de la imagen. Obliga al modelo a no depender de una única zona, como si una parte quedara oculta.

Finalmente, cada canal se normaliza con la media y la desviación estándar de ImageNet:

$$x_c \leftarrow \frac{x_c - \mu_c}{\sigma_c}, \qquad \mu = (0{,}485;\ 0{,}456;\ 0{,}406), \qquad \sigma = (0{,}229;\ 0{,}224;\ 0{,}225).$$

### Métricas de clasificación {#sec-m2-fund-metricas}

Para una clase $k$, $VP_k$ cuenta las imágenes correctamente asignadas a esa clase, $FP_k$ las predicciones de esa clase que pertenecen a otra y $FN_k$ las imágenes de esa clase clasificadas de otra manera. La precisión mide la fiabilidad de una predicción positiva y la sensibilidad mide qué fracción de los casos reales se capturó. El F1 es su media armónica. El F1 macro da el mismo peso a cada clase, incluida otras actividades, que tiene el menor soporte, y complementa la exactitud global. Para las alertas se calculan nuevamente los conteos al agrupar las clases en con alerta y sin alerta. En ese problema binario, los falsos positivos son falsas alarmas y los falsos negativos son distracciones omitidas.

$$\text{Precisión}_k = \frac{VP_k}{VP_k + FP_k}, \qquad \text{Sensibilidad}_k = \frac{VP_k}{VP_k + FN_k}, \qquad F1_k = \frac{2\, \text{Precisión}_k\, \text{Sensibilidad}_k}{\text{Precisión}_k + \text{Sensibilidad}_k},$$

$$\text{Exactitud} = \frac{1}{N} \sum_{i=1}^{N} \mathbb 1[\hat y_i = y_i], \qquad F1_{\text{macro}} = \frac{1}{K} \sum_{k=1}^{K} F1_k.$$

### Método de interpretabilidad {#sec-m2-fund-interpretabilidad}

Sea $y^c$ la puntuación de la clase $c$ antes del softmax y $A^k$ el $k$-ésimo mapa de activación de la última capa convolucional (576 mapas de 7 × 7 en el modelo elegido). Grad-CAM [@selvaraju2017] calcula la importancia de cada mapa para la clase como el promedio espacial de su gradiente, y combina los mapas con esos pesos:

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{i,j}}, \qquad L^c_{\text{Grad-CAM}} = \operatorname{ReLU}\!\left( \sum_k \alpha_k^c A^k \right),$$

donde $Z = 7 \cdot 7$ es el número de posiciones. Un peso $\alpha_k^c$ grande indica que aumentar ese mapa aumenta la puntuación de la clase; la ReLU conserva solo las regiones que aportan evidencia a favor de la clase. El mapa resultante se amplía por interpolación bilineal al tamaño de la imagen y se normaliza a $[0, 1]$ restando su mínimo y dividiendo por su máximo.

Para validar el método se usó la prueba de aleatorización de @adebayo2018: se calcula la correlación de Pearson entre el mapa del modelo entrenado, $L$, y el de la misma arquitectura con pesos aleatorios, $\tilde L$, sobre los píxeles $p$ de cada imagen,

$$r = \frac{\sum_p (L_p - \bar L)(\tilde L_p - \bar{\tilde L})}{\sqrt{\sum_p (L_p - \bar L)^2}\ \sqrt{\sum_p (\tilde L_p - \bar{\tilde L})^2}},$$

y se promedia sobre 20 imágenes de prueba. Una correlación cercana a 1 indicaría que el mapa no depende de lo aprendido; el valor obtenido, −0,14, indica lo contrario.
