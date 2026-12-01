# Módulo 3: recomendación de destinos de viaje {#sec-m3}

Cada cifra de esta sección sale de un script del repositorio y se puede regenerar. Cada nota indica el archivo de resultados del que sale el dato, dentro de `modulo3_recomendacion/results/`; cada carpeta la genera el script de `modulo3_recomendacion/src/` con el mismo nombre (`inventario.py`, `descriptivo.py`, `evidencia_tarea4.py`, `evidencia_tarea5.py`, etc.). Las decisiones están en la bitácora `modulo3_recomendacion/DECISIONES.md`.

## Datos {#sec-m3-datos}

### Fuente y archivos {#sec-m3-fuente}

Usamos el *Travel Recommendation Dataset* («India Travel Recommender System Dataset»), publicado en Kaggle por @mehra2024, en una única versión del 23 de enero de 2024. Son cuatro archivos CSV, descritos en la @tbl-m3-archivos-conjunto-datos.

Tabla: Archivos del conjunto de datos {#tbl-m3-archivos-conjunto-datos}

| Archivo | Qué contiene | Filas |
|----|----|----|
| `Expanded_Destinations.csv` | El **catálogo de destinos**: un ID, el nombre del lugar, el estado de India, el tipo de destino (playa, histórico, ciudad, naturaleza o aventura), una puntuación de popularidad y la mejor época para visitarlo. | 1000 |
| `Final_Updated_Expanded_Users.csv` | Los **usuarios**: un ID, nombre y correo (ficticios), las preferencias de viaje que declararon, el género y cuántos adultos y niños viajan. | 999 |
| `Final_Updated_Expanded_Reviews.csv` | Las **reseñas**: qué usuario reseñó qué destino, con una calificación de 1 a 5 y un texto corto. | 999 |
| `Final_Updated_Expanded_UserHistory.csv` | El **historial de visitas**: qué usuario visitó qué destino, en qué fecha y con qué calificación de la experiencia (1 a 5). | 999 |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/tabla_01.csv`.

Los dos primeros archivos describen **quién** es cada usuario y **qué** es cada destino. Los dos últimos registran **interacciones**, es decir, momentos en que un usuario tuvo contacto con un destino; son la materia prima del recomendador. Ninguna tabla tiene datos faltantes, IDs repetidos ni interacciones que apunten a usuarios o destinos inexistentes.

### Lo que pide el enunciado, punto por punto {#sec-m3-cifras}

La @tbl-m3-cifras-clave-conjunto reúne las cifras que pide el enunciado.

Tabla: Cifras clave del conjunto de datos {#tbl-m3-cifras-clave-conjunto}

| Medida | Valor |
|----|----|
| Usuarios en el catálogo (con ≥ 1 interacción) | 999 (858) |
| Destinos (IDs) en el catálogo (con ≥ 1 interacción) | 1000 (866) |
| Lugares reales distintos | 5 |
| Interacciones: reseñas + historial | 999 + 999 = 1998 |
| Escala de las calificaciones | enteros de 1 a 5 |
| Densidad de la matriz usuario–destino (una tabla / unión) | 0,10 % / 0,20 % |
| Interacciones por usuario activo (media) | 2,33 |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/` (tablas 3, 11 y 12).

#### Número de usuarios, destinos e interacciones

Hay **999 usuarios**, de los cuales 858 tienen al menos una interacción, y **1000 destinos** (IDs), de los cuales 866 tienen al menos una. *Pero* esos 1000 IDs son en realidad **5 lugares** (Taj Mahal, Goa Beaches, Jaipur City, Kerala Backwaters y Leh Ladakh), cada uno repetido 200 veces. En total hay **1998 interacciones**: 999 reseñas y 999 visitas (@tbl-m3-cifras-clave-conjunto).

#### Escala de las calificaciones

Ambas tablas de interacciones califican con **enteros de 1 a 5**. Las cinco notas aparecen casi con la misma frecuencia (≈ 20 % cada una). Una prueba chi-cuadrado, que compara lo observado con lo que pasaría si todas las notas fueran igual de probables, no rechaza que la distribución sea uniforme (p-valor = 0,66 en reseñas y p-valor = 0,12 en historial). Esto es poco habitual en datos reales, donde suelen predominar las notas altas.

#### Densidad de la matriz usuario–destino

Si se arma una tabla con un usuario por fila y un destino por columna, solo el **0,20 %** de las celdas tiene información: 1998 / (999 × 1000). Con una sola de las tablas de interacciones sería el 0,10 % (@tbl-m3-cifras-clave-conjunto). Es una matriz extremadamente dispersa: casi todo lo que el modelo debe predecir es desconocido. Además, 252 usuarios tienen una sola interacción y 134 destinos no tienen ninguna.

#### Variables disponibles de usuarios y destinos

La @tbl-m3-variables-destinos-usuarios lista las variables de cada entidad.

Tabla: Variables de destinos y usuarios {#tbl-m3-variables-destinos-usuarios}

| De los destinos | Valores | De los usuarios | Valores |
|----|----|----|----|
| `Type` | Beach, Historical, City, Nature, Adventure | `Preferences` | 3 perfiles: «Beaches, Historical», «City, Historical», «Nature, Adventure» |
| `State` | 5 estados de India | `Gender` | Female 496, Male 503 |
| `Popularity` | continua, de 7,5 a 9,5 | `NumberOfAdults` | 1 o 2 |
| `BestTimeToVisit` | 5 temporadas | `NumberOfChildren` | 0, 1 o 2 |
| `Name` | 5 nombres de lugar | `Name`, `Email` | ficticios (20 nombres repetidos); no se usan |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/tabla_13.csv`.

En el destino, `Type`, `State`, `BestTimeToVisit` y `Name` dicen **lo mismo**: cada lugar tiene un único tipo, estado y temporada. En la práctica, el destino tiene una sola variable categórica con 5 niveles (el lugar) más una numérica (`Popularity`).

### ¿Reales o sintéticos? {#sec-m3-sinteticos}

**Son sintéticos.** Lo sostienen dos tipos de evidencia.

**Lo que dice la fuente.** El autor escribe que el conjunto «was generated for educational and research purposes» (fue *generado* con fines educativos) y que los perfiles se «enriquecieron» con diversidad de género [@mehra2024]. No describe de dónde salieron los datos ni cómo se recolectaron.

**Lo que muestran los datos.** La @tbl-m3-evidencia-interna-datos resume patrones que un registro real de turistas no tendría.

Tabla: Evidencia interna de que los datos son sintéticos {#tbl-m3-evidencia-interna-datos}

| Patrón | Detalle | Evidencia |
|----|----|----|
| 5 lugares clonados | El lugar de cada destino lo determina una fórmula, (ID − 1) mod 5; solo `Popularity` cambia entre copias. | `results/inventario/` (tablas 2 y 3) |
| Ciclos exactos de 3 | Preferencias, fecha de visita y texto de la reseña se repiten en ciclos exactos (por ejemplo, 333 visitas en cada una de solo 3 fechas). | `results/inventario/tabla_02.csv` |
| Texto sin relación con el destino | «Loved the beaches!» aparece en el Taj Mahal (63 veces) y en las montañas de Leh Ladakh (80) tanto o más que en las playas de Goa (65) (chi-cuadrado, p-valor = 0,88). | `results/inventario/tabla_07.csv` |
| Notas uniformes | ≈ 20 % cada nota (p-valor = 0,66 y 0,12); sin relación con `Popularity` (correlación 0,04 en reseñas y 0,03 en historial). | `results/inventario/` (tablas 4 y 5) |
| Tablas que no se cruzan | Ninguna persona reseñó un destino que aparezca en su historial de visitas. | `results/inventario/tabla_08.csv` |

Nota. Elaboración propia a partir de @mehra2024.

Hay una relación débil entre lo que el usuario dice preferir y lo que visita: el 42,3 % de sus interacciones van a un tipo de destino preferido, frente al 40 % que se esperaría por azar (permutación, p-valor = 0,019). Sin embargo, esa diferencia **no se sostiene** cuando se corrige por hacer varias pruebas a la vez (p-valor corregido = 0,11; @sec-m3-hipotesis). Es, en el mejor de los casos, una relación débil e incierta.

### ¿Qué implica para nuestras conclusiones? {#sec-m3-implicaciones}

- **No hablamos de turistas reales.** Ningún resultado se puede usar para afirmar algo sobre los viajeros de India ni sobre los clientes de la empresa. El módulo demuestra el **método** (cómo se construye, evalúa y compara un recomendador), no un hallazgo de negocio.
- **Hay muy poca relación en los datos que permita predecir.** Si las interacciones son casi aleatorias, ningún modelo puede acertar mucho. Esperamos métricas bajas y diferencias pequeñas entre modelos. Por eso incluiremos un recomendador **aleatorio** como mínimo de referencia, y antes de afirmar que un modelo es mejor que otro lo compararemos con 30 semillas y con pruebas que tratan a los usuarios evaluados como muestra.
- **Si la red supera a la popularidad, ya sabemos dónde buscar la causa.** El único indicio de algo que permita predecir es la débil relación entre preferencias y tipo de destino, y solo un modelo con variables de contenido podría aprovecharla. Lo más probable es que ningún modelo supere claramente al azar.
- **El catálogo real tiene 5 lugares.** Esto obliga a la decisión de modelado que sigue.

### Decisiones sobre los datos {#sec-m3-decisiones}

Cada decisión se cuenta como *qué hicimos → por qué → qué descartamos → qué costo tiene*. La @tbl-m3-cifras-respaldan-decisiones resume las cifras que las respaldan.

#### Decisión 1. Destinos: 1000 IDs para el modelo, 5 lugares para el cliente

Aunque el conjunto trae 1000 `DestinationID`, en realidad son solo 5 lugares. Si trabajáramos con los 5 lugares, casi todo lo que pide el enunciado dejaría de tener sentido: un top-K solo podría tener K entre 1 y 4, la cobertura saldría siempre en 100 %, no habría cola larga y la proyección de embeddings tendría apenas 5 puntos. Por eso el modelo y las métricas tratan cada ID como un ítem distinto: así hay 1000 candidatos y se puede medir de verdad si un modelo ordena mejor que el azar. Como para el negocio lo que importa es el lugar, al cliente se le muestran lugares (tomando el mejor puntaje de cada uno), y la concentración se analiza también por lugar.

#### Decisión 2. Interacciones: unir las reseñas y el historial de visitas

Para evaluar a un usuario necesitamos al menos 2 interacciones suyas: una para que el modelo lo conozca y otra que se esconde para ver si el modelo la adivina. Con una sola tabla, solo unos 260 usuarios cumplen esa condición; al unirlas son 606. La unión no genera duplicados, porque ningún par usuario–destino aparece en ambas tablas. El costo es mezclar dos tipos de evento (reseñar y visitar); guardamos una columna `fuente` por si después queremos separarlos.

#### Decisión 3. Calificaciones: toda interacción cuenta como positiva

La alternativa era quedarse solo con las notas 4 y 5 («le gustó»), pero eso solo tiene sentido si la nota contiene información. Aquí las notas son uniformes y no se relacionan con nada, así que filtrar eliminaría interacciones al azar sin dejar datos más limpios, y los usuarios evaluables bajarían de 606 a 181. Cada interacción se interpreta como «el usuario mostró interés en ese destino». La limitación es que el modelo no distingue una visita que gustó de una que no.

Tabla: Cifras que respaldan las decisiones sobre los datos {#tbl-m3-cifras-respaldan-decisiones}

| Definición | Interacciones | Usuarios evaluables (≥ 2) | Comentario |
|----|----|----|----|
| Solo reseñas | 999 | 269 |  |
| Solo historial | 999 | 258 |  |
| **Unión (elegida)** | **1998** | **606** | sin duplicados |
| Unión, solo nota ≥ 3 | 1167 | 324 |  |
| Unión, solo nota ≥ 4 | 781 | 181 |  |
| Si se agrupara en 5 lugares | 1998 | — | K ≤ 4; HitRate@5 del azar = 100 % (trivial) |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/` (tablas 8, 9 y 10).

## Caso de uso (tarea 1) {#sec-m3-caso-uso}

**Dónde y cuándo (en el negocio).** La recomendación aparecería en la página de inicio de la app o la web de la empresa, en una sección «Destinos para ti», cuando el cliente entra a su cuenta. Para un cliente sin historial, se mostraría en cuanto indique sus preferencias de viaje.

**En nuestro prototipo.** La aplicación web simula ese momento sin registro ni base de datos. Se elige un usuario existente del conjunto de datos (el equivalente a «iniciar sesión») o se llena un formulario de preferencias para un cliente nuevo. Las recomendaciones se calculan al instante con el modelo guardado, y el perfil nuevo no se almacena.

**Cuántos destinos.** Al cliente se le muestran **3 lugares**: una lista corta se lee como una recomendación y no como un catálogo. Como el catálogo real tiene solo 5 lugares, 3 ya es el 60 % de la oferta, una limitación del conjunto de datos. Para medir la calidad del modelo usamos una lista de **10 destinos (K = 10)** sobre los 1000 IDs. Es el valor habitual en la literatura de recomendadores; @he2017, por ejemplo, reportan sus resultados con listas de 10. Además permite distinguir un buen modelo del azar, que acertaría ≈ 1 % de las veces.

**¿Se recomiendan lugares ya visitados?** Sí, marcados como «Ya lo visitaste, ¿vuelves?». La @tbl-m3-lugares-nuevos-disponibles muestra por qué. Uno de cada tres «próximos viajes» (33,8 %) es un regreso a un lugar conocido. Además, si se excluyeran, el 23 % de los usuarios tendría menos de 3 lugares para ver: con menos opciones aumenta el riesgo de que ninguna le interese y el cliente se vaya sin elegir. Incluir un lugar ya conocido como alternativa mantiene siempre 3 opciones.

Tabla: Lugares nuevos disponibles si se excluyeran los ya visitados {#tbl-m3-lugares-nuevos-disponibles}

| Lugares nuevos disponibles | Usuarios |
|----------------------------|----------|
| 4                          | 322      |
| 3                          | 339      |
| 2                          | 148      |
| 1                          | 45       |
| 0                          | 4        |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/tabla_14.csv`. El 33,8 % sale de una partición exploratoria (1 interacción escondida al azar por usuario con ≥ 2; 606 usuarios).

**Qué sabemos del usuario en ese momento.** De un cliente con historial conocemos sus preferencias declaradas, su género, cuántos adultos y niños viajan, y qué destinos reseñó o visitó antes. De un cliente nuevo solo sabemos lo que indicó en el formulario (preferencias y tamaño del grupo); ese caso se trata en la pregunta de negocio 1.

## Análisis descriptivo (tarea 2) {#sec-m3-descriptivo}

**Idea que guía el análisis.** Para saber si un patrón dice algo sobre las preferencias de los viajeros, lo comparamos con lo que produciría **el puro azar**: las mismas 1998 interacciones repartidas sin ninguna preferencia. Si los datos se parecen al azar, el patrón no revela nada. Aquí se usan todas las interacciones, porque se describe el conjunto de datos y no se evalúan modelos.

### Interacciones por usuario y por destino {#sec-m3-interacciones}

Contando los 999 usuarios (incluidos los 141 sin interacciones), cada usuario tiene en promedio 2 interacciones, y cada destino (ID) también 2. Para saber si esa distribución dice algo, la comparamos con la que produciría el azar. Si las interacciones se hubieran sorteado al azar, cada una de las $N = 1998$ caería en cualquiera de los 1000 destinos con la misma probabilidad, $p = 1/1000 = 0{,}001$. Así, el número de interacciones de un destino concreto es el número de «aciertos» en 1998 intentos independientes con probabilidad 0,001: una variable binomial, $B(N = 1998,\ p = 0{,}001)$.

Cuando $N$ es grande y $p$ es pequeño, la binomial se aproxima muy bien por una distribución de Poisson con media $\lambda = N \cdot p$, cuya fórmula es más simple:

$$P(k) = \frac{e^{-\lambda}\,\lambda^k}{k!}, \qquad \lambda = 1998 \times 0{,}001 = 1{,}998 \approx 2.$$

Con los usuarios pasa lo mismo: cada interacción pertenece a cualquiera de los 999 usuarios con $p = 1/999$, así que $\lambda = 1998/999 = 2$. Multiplicando $P(k)$ por el número de destinos (1000) o de usuarios (999) se obtienen los valores esperados de la @tbl-m3-valores-esperados-azar. Por ejemplo, se esperarían $1000 \times e^{-1{,}998} \times 1{,}998 \approx 270{,}9$ destinos con una sola interacción, y hay 271.

Tabla: Valores esperados por azar (Poisson) frente a los observados {#tbl-m3-valores-esperados-azar}

| Interacciones (*k*) | Usuarios esperados (λ = 2) | Usuarios observados | Destinos esperados (λ = 1,998) | Destinos observados |
|----|----|----|----|----|
| 0 | 135,2 | 141 | 135,6 | 134 |
| 1 | 270,4 | 252 | 270,9 | 271 |
| 2 | 270,4 | 280 | 270,7 | 270 |
| 3 | 180,3 | 195 | 180,3 | 184 |
| 4 | 90,1 | 79 | 90,0 | 89 |
| 5 | 36,1 | 31 | 36,0 | 37 |
| 6 | 12,0 | 17 | 12,0 | 11 |
| ≥ 7 | 4,5 | 4 | 4,5 | 4 |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_01.csv`.

La @fig-m3-interacciones-usuario-destino muestra que la forma de ambas distribuciones es muy parecida a la del azar, y las pruebas de bondad de ajuste (chi-cuadrado) no permiten rechazar que provengan de una Poisson (p-valor = 0,28 por usuario y p-valor = 0,998 por destino). Es decir, no hay destinos más populares ni usuarios más activos de lo que produciría el azar, y por eso no hay cola larga. Esto no dice si cada usuario prefiere ciertos tipos de destino; esa relación se analiza aparte.

![Interacciones por usuario y por destino frente a lo esperado por azar](modulo3_recomendacion/figures/descriptivo_cola_larga.png){#fig-m3-interacciones-usuario-destino}

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_01.csv`. Regenerable con `src/descriptivo.py`.

En datos reales de turismo, unos pocos destinos famosos y unos pocos viajeros frecuentes concentran gran parte de la actividad, lo que produce una cola larga: muchos destinos y usuarios con muy poca actividad y unos pocos con muchísima.

### Concentración en los destinos populares {#sec-m3-concentracion}

La pregunta es si unos pocos destinos se llevan la mayoría de las interacciones. Se responde con tres medidas, y las tres se comparan con lo que daría el **azar**: repartir las mismas 1998 interacciones entre los 1000 destinos al azar, 2000 veces (simulación).

- **Curva de Lorenz** (@fig-m3-concentracion-interacciones-destino, izquierda). Se ordenan los destinos de menos a más interacciones. Cada punto dice: «el *x* % de los destinos con menos interacciones acumula el *y* % de todas las interacciones». Si todos tuvieran lo mismo, la curva sería la diagonal punteada; cuanto más se hunde por debajo de ella, más concentrada está la actividad.
- **Coeficiente de Gini.** Resume la curva en un número: el doble del área entre la diagonal y la curva. Vale 0 si el reparto es perfectamente parejo y 1 si un solo destino se lo lleva todo.
- **Participación del top 10 %.** Qué porcentaje de las interacciones se llevan los 100 destinos con más interacciones. Es la medida más fácil de comunicar al negocio.

**Cómo se obtiene el rango del azar.** Se reparten las mismas 1998 interacciones entre los 1000 destinos como si cada una lanzara un dado de 1000 caras (distribución multinomial), se calcula el Gini de ese reparto y se repite 2000 veces. Se ordenan los 2000 valores y se quita el 2,5 % de cada extremo: lo que queda, de 0,369 a 0,402 (percentiles 2,5 y 97,5), es lo que la pura suerte produce. El p-valor sale de las mismas simulaciones: 1219 de 2000 tuvieron un Gini igual o mayor que el observado (1219/2000 = 0,61). Así, los valores *observados* (porcentaje de cada lugar, top 10 %, Gini, curva y barras azules) salen de contar los datos reales; solo la *referencia* (rango, banda gris, top 10 % del azar y p-valores) sale de la simulación. El 20 % por lugar es simplemente 1/5. El detalle paso a paso está en la teoría del módulo (`modulo3_recomendacion/teoria/`).

![Concentración de las interacciones por destino y por lugar](modulo3_recomendacion/figures/descriptivo_concentracion.png){#fig-m3-concentracion-interacciones-destino}

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_02.csv`. La banda gris es el 95 % de 2000 simulaciones de reparto aleatorio.

Tabla: Concentración observada frente a la del azar {#tbl-m3-concentracion-observada-azar}

| Nivel | Gini observado | Gini del azar (95 %) | p-valor | Top 10 % observado | Top 10 % azar |
|----|----|----|----|----|----|
| 1000 IDs | 0,383 | 0,369–0,402 | 0,61 | 23,6 % | 23,8 % |
| 5 lugares | 0,025 | 0,009–0,040 | 0,37 | — | — |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_02.csv`. Gini: 0 = reparto parejo, 1 = todo en un destino. p-valor: proporción de las 2000 simulaciones al azar con un Gini igual o mayor que el observado. El top 10 % no aplica a 5 lugares (sería medio lugar).

La curva de Lorenz parece mostrar concentración: el 13,4 % de los destinos no tiene interacciones y el 10 % con más se lleva el 23,6 %. Pero la referencia correcta no es la diagonal, sino el azar, porque con 2 interacciones por destino en promedio la suerte ya deja destinos con 0 y otros con 7 (la Poisson de la @sec-m3-interacciones). La curva queda dentro de la banda del azar, y la @tbl-m3-concentracion-observada-azar lo confirma: el Gini (0,383) cae en el rango del azar (0,369–0,402, p-valor = 0,61) y el top 10 % es casi idéntico (23,6 % frente a 23,8 %). Por lugar real ocurre lo mismo: los 5 lugares reciben entre el 18,8 % y el 21,1 %, cerca del 20 % parejo (p-valor = 0,37). En conclusión, no hay destinos «estrella»: la popularidad tendrá poco que aprovechar como recomendador, y esta es la base de la pregunta de negocio 2 (concentración de la demanda).

### Usuarios con pocas interacciones {#sec-m3-pocas}

De los 999 usuarios, 141 (14,1 %) no tienen ninguna interacción, 252 (25,2 %) tienen exactamente una y, en total, el 67,4 % tiene 2 o menos. Solo 52 (5,2 %) tienen 5 o más; la mediana es 2 y el máximo, 7 (@tbl-m3-usuarios-numero-interacciones). Esto explica por qué el recomendador tiene tan poca información por usuario, y por qué conviene evaluar por separado a los usuarios con pocas y con muchas interacciones (tarea 6).

Tabla: Usuarios según su número de interacciones {#tbl-m3-usuarios-numero-interacciones}

| Usuarios con…   | Usuarios | \% del total |
|-----------------|----------|--------------|
| 0 interacciones | 141      | 14,1 %       |
| exactamente 1   | 252      | 25,2 %       |
| 2 o menos       | 673      | 67,4 %       |
| 3 o más         | 326      | 32,6 %       |
| 5 o más         | 52       | 5,2 %        |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_03.csv`.

### Hipótesis sobre qué explica las preferencias {#sec-m3-hipotesis}

Planteamos seis hipótesis razonables sobre qué haría que un viajero prefiera un destino. Cada una se contrasta así: la **hipótesis nula (H₀)** dice que *no* hay relación, la **alternativa (H₁)** dice que sí la hay, y la prueba mide si los datos son lo bastante raros bajo H₀ como para rechazarla, con un nivel de significancia α = 0,05 (@tbl-m3-hipotesis-sobre-preferencias).

Tabla: Hipótesis sobre las preferencias, pruebas y decisión {#tbl-m3-hipotesis-sobre-preferencias}

| Hipótesis | H₀ y H₁ | Prueba y estadístico | Resultado | p-valor | p-valor corregido | Decisión (α = 0,05) |
|----|----|----|----|----|----|----|
| 1. Visitan los tipos de destino que dicen preferir | **H₀:** el tipo visitado es independiente del perfil de preferencias. **H₁:** depende del perfil | Chi-cuadrado de independencia, perfil × tipo: χ² = 18,35; gl = 8 | coinciden 42,3 % frente a ≈ 40 % del azar | 0,019 | 0,113 | no se rechaza H₀ |
| 2. Con niños eligen más playa y naturaleza | **H₀:** el tipo visitado es independiente de viajar con niños. **H₁:** depende de viajar con niños | Chi-cuadrado de independencia, con/sin niños × tipo: χ² = 6,13; gl = 4 | playa y naturaleza: 38,9 % con niños frente a 41,1 % sin niños | 0,190 | 1,000 | no se rechaza H₀ |
| 3. Viajar solo o con otro adulto cambia el destino | **H₀:** el tipo visitado es independiente del número de adultos. **H₁:** depende del número de adultos | Chi-cuadrado de independencia, adultos (1 o 2) × tipo: χ² = 6,60; gl = 4 | — | 0,159 | 0,952 | no se rechaza H₀ |
| 4. El género cambia el destino | **H₀:** el tipo visitado es independiente del género. **H₁:** depende del género | Chi-cuadrado de independencia, género × tipo: χ² = 0,40; gl = 4 | — | 0,982 | 1,000 | no se rechaza H₀ |
| 5. Mayor `Popularity` atrae más interacciones | **H₀:** ρ = 0 (no hay relación). **H₁:** ρ ≠ 0 (bilateral) | Correlación de Spearman entre `Popularity` e interacciones (1000 IDs) | ρ = −0,011 | 0,721 | 1,000 | no se rechaza H₀ |
| 6. Visitan en la mejor temporada del destino | **H₀:** el % de visitas en temporada es el del azar (72,6 %). **H₁:** es mayor que el del azar (unilateral) | Permutación, 2000 repeticiones (solo historial) | 73,0 % en temporada | 0,295 | 1,000 | no se rechaza H₀ |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/descriptivo/tabla_04.csv`. En las cuatro pruebas chi-cuadrado, la menor frecuencia esperada es 123, muy por encima del mínimo de 5 que exige la prueba. p-valor corregido = mín(1; 6 × p-valor), corrección de Bonferroni con m = 6.

**Qué es el p-valor corregido.** Si se hacen muchas pruebas, alguna saldrá «significativa» por pura suerte: con 6 pruebas y α = 0,05, la probabilidad de al menos un falso positivo es 1 − 0,95^6^ ≈ 26 %. La corrección de Bonferroni lo evita multiplicando cada p-valor por el número de pruebas, p-valor corregido = mín(1; 6 × p-valor) [@bland1995], y se rechaza H₀ solo si el p-valor corregido es menor que 0,05. Es lo mismo que exigir que el p-valor original sea menor que 0,05/6 ≈ 0,0083. Por ejemplo, la hipótesis 1 tiene p-valor = 0,019: sola parecería significativa, pero corregida queda en 6 × 0,019 = 0,113 \> 0,05.

**Decisión.** En las seis hipótesis **no hay evidencia suficiente para rechazar H₀**: ningún p-valor corregido baja de 0,05. Esto no demuestra que la relación no exista; dice que estos datos no alcanzan para afirmarla.

**Conclusión de la tarea 2.** Ninguna de las explicaciones razonables de las preferencias se sostiene en estos datos. Las interacciones se comportan como si se hubieran asignado al azar, lo que es coherente con que el conjunto sea sintético. Para el modelado, esto significa que esperamos que ningún modelo supere con claridad al azar, y que cualquier diferencia pequeña debe confirmarse con 30 semillas y con pruebas que tratan a los usuarios evaluados como muestra antes de afirmarse.

## Partición (tarea 3) {#sec-m3-particion}

**Cómo las partimos: «dejar uno fuera» por usuario.** A cada usuario con al menos 2 interacciones le escondemos una, elegida al azar, para prueba. Si tiene al menos 3, le escondemos otra para validación. Todo lo demás va a entrenamiento. La @tbl-m3-ejemplos-reales-particion muestra tres usuarios reales. Por ejemplo, la usuaria 1 visitó Goa Beaches y el Taj Mahal: el modelo aprende de Goa, y al final comprobamos si entre sus 10 recomendaciones aparece el Taj Mahal que le escondimos.

Tabla: Ejemplos reales de la partición {#tbl-m3-ejemplos-reales-particion}

| Usuario | Interacciones | Entrenamiento | Validación | Prueba |
|----|----|----|----|----|
| 6 | 1 | Jaipur City (963) | — | — |
| 1 | 2 | Goa Beaches (467) | — | Taj Mahal (941) |
| 16 | 4 | Leh Ladakh (970), Taj Mahal (176) | Leh Ladakh (40) | Jaipur City (113) |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `data/processed/interacciones.csv` (semilla 0). Entre paréntesis, el ID del destino.

**Qué pasa con los usuarios que tienen una sola interacción.** Son 252. Su interacción se usa para entrenar, porque le enseña al modelo sobre ese destino. Para algunos destinos es la única información disponible: el destino 963 solo aparece en entrenamiento por el usuario 6. Lo que no se puede es evaluarlos, porque no queda nada que esconderles.

**Por qué esta forma y no otra.** La @tbl-m3-comparacion-estrategias-particion compara las alternativas.

Tabla: Comparación de estrategias de partición {#tbl-m3-comparacion-estrategias-particion}

| Estrategia | Entrenamiento / validación / prueba | Usuarios de prueba | Usuarios de prueba sin entrenamiento | IDs de prueba no vistos |
|----|----|----|----|----|
| Temporal | No viable: el historial tiene solo 3 fechas, repetidas en ciclo, y las reseñas no tienen fecha. |  |  |  |
| Aleatoria 80/10/10 | 1586 / 213 / 199 | 181 | 18,8 % | 21,1 % |
| **Dejar uno fuera (elegida)** | **1066 / 326 / 606** | **606** | **0 %** | 33,7 % |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/inventario/tabla_15.csv` (semilla 0). «IDs de prueba no vistos» se mide contra el conjunto de entrenamiento solo, para comparar las estrategias en igualdad de condiciones.

La partición aleatoria dejaría a casi uno de cada cinco usuarios de prueba sin nada en entrenamiento, y solo evaluaría 181 usuarios. Dejar uno fuera garantiza que todo usuario evaluado tiene historial, que es la situación del caso de uso (un cliente que inicia sesión y ya ha viajado).

**Un hallazgo que sale de la partición: los «IDs fríos».** Muchos destinos escondidos son IDs que nadie tocó en los datos con los que aprende el modelo. Un modelo que solo conoce IDs, como la popularidad o la factorización de matrices, no tiene información sobre ellos y solo los acertaría por casualidad, así que su tasa de aciertos tiene un máximo. Ese máximo depende del momento: al ajustar (aprende con entrenamiento y se mide en validación), el 34,4 % de los destinos escondidos es frío y el máximo es 65,6 %; en la evaluación final (aprende con entrenamiento + validación y se mide en prueba), el 22,6 % es frío y el máximo es 77,4 % (@sec-m3-posible, @tbl-m3-casos-acertar-es). Un modelo que conoce el contenido («este ID es un Taj Mahal») no tiene ese límite. Es una razón concreta para usar variables de contenido en la red.

**Cómo se usan los conjuntos.** Elegimos la configuración de cada modelo entrenando con el conjunto de entrenamiento y midiendo en validación. Con la configuración ganadora volvemos a entrenar con entrenamiento + validación (1392 interacciones) y medimos una sola vez en prueba. Todos los modelos y las 30 repeticiones con semillas distintas usan exactamente la misma partición.

## Preprocesamiento {#sec-m3-preprocesamiento}

El script `src/preprocesar.py` aplica las decisiones anteriores y genera los archivos que leen **todos** los modelos y la app. Usar los mismos archivos es lo que garantiza la comparación justa. Las transformaciones son:

- Se unen reseñas e historial, y cada interacción queda marcada con su conjunto (entrenamiento, validación o prueba).
- Se eliminan el nombre y el correo de los usuarios: son ficticios (20 valores repetidos) y no aportan nada.
- Las preferencias pasan de texto («Beaches, Historical») a **cinco casillas**, una por tipo de destino, marcadas o no. Así el modelo acepta cualquier combinación, incluida una que un cliente nuevo marque en la app aunque no exista en los datos.
- Los IDs de usuarios (1–999) y de destinos (1–1000) son consecutivos, así que se usan directamente como posición.

El script **verifica automáticamente** que ningún par de validación o prueba aparezca en entrenamiento, que todo usuario evaluado tenga historial, que haya una sola interacción por usuario en validación y en prueba, y que no se pierda ni se duplique ninguna interacción. Si una verificación falla, se detiene.

**Limitación.** En los datos solo hay 3 combinaciones de preferencias. Un perfil nuevo con otra combinación (por ejemplo, Beach + Nature) obliga al modelo a extrapolar.

## Modelos de referencia (tarea 4) {#sec-m3-referencias}

Usamos tres modelos de referencia: el **azar**, la **popularidad** y la **factorización de matrices**. El azar se incluye porque la tarea 2 mostró que las interacciones se comportan como aleatorias: es el mínimo que cualquier modelo útil debe superar.

Si un modelo acierta igual que el azar, hay dos explicaciones posibles: que los datos no tengan una relación que permita predecir (por ejemplo, que quienes visitan un destino tiendan a visitar otros, o que las preferencias se relacionen con lo que se visita), que es lo que anticipa la tarea 2; o que el código tenga un error. Con los datos reales las dos dan el mismo resultado. Para distinguirlas, antes de usar la factorización con los datos reales la probamos con datos simulados en los que esa relación sí existe (@sec-m3-simulados-mf).

### Qué puede lograr cada modelo, antes de entrenarlo {#sec-m3-posible}

Antes de entrenar, contamos en cuántos de los usuarios evaluados es **posible** acertar. Cada usuario tiene un destino escondido, y la @tbl-m3-casos-acertar-es dice, para cada familia de modelos, en cuántos de esos casos el modelo tiene alguna forma de ponerlo arriba. Se mide en los dos momentos: el *ajuste*, en el que el modelo aprende con entrenamiento y se mide en validación para elegir su configuración, y el *final*, en el que aprende con entrenamiento + validación y se mide una sola vez en prueba.

**Qué es un «modelo solo de IDs».** Es un modelo que conoce cada destino solo por su número (ID) y sus interacciones, sin saber qué lugar es ni de qué tipo; aquí lo son la popularidad y la factorización de matrices. Si el ID 941 no aparece en lo aprendido, ninguno de los dos sabe que es un Taj Mahal; una red con variables de contenido (tarea 5) sí lo sabe.

Tabla: Casos en los que acertar es posible, según la familia de modelos {#tbl-m3-casos-acertar-es}

| Pregunta, para cada usuario evaluado | Ajuste (326 usuarios) | Final (606 usuarios) | Cómo leerlo |
|----|----|----|----|
| ¿Con qué probabilidad el azar pone su destino escondido en el top-10? | 1,0 % | 1,0 % | Es el mínimo: 10 de unos 1000 destinos. |
| ¿Su destino escondido es un ID que nadie tocó en lo aprendido («ID frío»)? | 112 (34,4 %) | 137 (22,6 %) | Un modelo que solo usa IDs no sabe nada de esos destinos y solo los acertaría por casualidad. |
| ¿En cuántos casos es posible acertar con un modelo que solo usa IDs? | 214 (65,6 %) | 469 (77,4 %) | Los que no son fríos: es el máximo posible de la popularidad y de la factorización. |
| ¿En cuántos casos KNN puede darle algún puntaje a su destino escondido? | 0 (0,0 %) | 1 (0,2 %) | Para eso, otro usuario debe compartir ese destino con uno de los suyos. Casi nunca pasa, así que KNN fallaría casi siempre. |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea4_evidencia/tabla_01.csv` (`src/evidencia_tarea4.py`). Son casos en los que acertar es posible, no aciertos; los aciertos reales de cada modelo están en la @tbl-m3-modelos-referencia-prueba.

La tabla decide el filtrado colaborativo: KNN solo tiene casos posibles en el 0–0,2 % de los usuarios, así que fallaría casi siempre, se ajuste como se ajuste. Por eso usamos **factorización de matrices**, que puede puntuar cualquier destino visto al aprender (469 casos posibles de 606).

### Los tres modelos y cómo se evalúan {#sec-m3-modelos-ref}

- **Azar.** Un puntaje aleatorio para cada destino.
- **Popularidad.** El puntaje de un destino es su número de interacciones en lo aprendido, y a todos los usuarios se les recomienda lo mismo. No usamos la columna `Popularity` del conjunto, porque no tiene relación con las interacciones (hipótesis 5, @tbl-m3-hipotesis-sobre-preferencias).
- **Factorización de matrices con BPR** [@koren2009]. Cada usuario $u$ y cada destino $i$ tienen un vector de $d$ números que se aprende, y el puntaje es su producto punto, $\hat y_{ui} = \mathbf p_u^\top \mathbf q_i$. Para entrenar se forman tríos $(u, i, j)$: $i$ es un destino que $u$ visitó y $j$ uno que no, escogido al azar. La pérdida
  $$\mathcal L = -\ln \sigma\!\left(\hat y_{ui} - \hat y_{uj}\right) + \lambda\left(\lVert\mathbf p_u\rVert^2 + \lVert\mathbf q_i\rVert^2 + \lVert\mathbf q_j\rVert^2\right)$$

  premia que lo visitado quede por encima de lo no visitado, que es justo lo que mide un top-K [@rendle2009]. El segundo término, la regularización, castiga los vectores grandes para que el modelo no memorice. Tiene $(999 + 1000)\,d$ parámetros entrenables. La formulación completa y la derivación de la pérdida están en la @sec-m3-fundamentacion.

**Cómo se evalúan, igual para los tres.** Todos se miden con el mismo código (`src/evaluacion.py`). Para cada usuario se ordenan los **1000 destinos completos**, sin muestrear y sin contar los destinos (IDs) que el usuario ya tiene en lo aprendido: no se le vuelven a recomendar, aunque sí otros IDs del mismo lugar; los empates se rompen al azar; y se busca en qué posición quedó el destino escondido. Como cada usuario tiene un solo destino escondido, HitRate@K y Recall@K coinciden (1 si el destino está entre los K primeros), Precision@K es HitRate@K / K y NDCG@K vale $1/\log_2(\text{posición} + 2)$ si hay acierto, de modo que premia acertar arriba. La cobertura@K es el porcentaje de los 1000 destinos que aparece en algún top-K. Como el cliente ve **lugares** y no IDs (decisión 1), también medimos por lugar: cada lugar recibe el mejor puntaje de sus IDs, se ordenan los 5 lugares y se mira si el lugar del destino escondido está entre los 3 que vería el cliente (HitRate@3 por lugar, la métrica principal; el azar da 60 %) o si queda primero (HitRate@1 por lugar; el azar da 20 %). Estas métricas se fijaron antes de entrenar la red y se aplican igual a todos los modelos. Cada modelo se corre con 30 semillas. El evaluador se probó con un ejemplo calculado a mano, con empates y con el azar en los datos reales (`src/probar_evaluacion.py`).

### ¿El código funciona? Prueba con datos de respuesta conocida {#sec-m3-simulados-mf}

Si la factorización acierta igual que el azar, puede ser porque los datos no tienen una relación que permita predecir o porque el código tiene un error, y con los datos reales no se distingue. Por eso la probamos primero con datos simulados del mismo tamaño en los que esa relación **sí** existe: 50 grupos de 20 destinos, y cada usuario visita 4 destinos de su grupo. Lo mejor que puede hacer un modelo es adivinar el grupo, lo que da un máximo de HitRate@10 = 10/17 ≈ 59 %. La @tbl-m3-factorizacion-matrices-datos muestra el resultado.

Tabla: Factorización de matrices con datos simulados (d = 16) {#tbl-m3-factorizacion-matrices-datos}

| Modelo                  | λ       | Pérdida final | HitRate@10 |
|-------------------------|---------|---------------|------------|
| Azar                    | —       | —             | 0,9 %      |
| Popularidad             | —       | —             | 0,5 %      |
| Factorización (BPR)     | 0,0001  | 0,007         | 12,8 %     |
| Factorización (BPR)     | 0,001   | 0,029         | 15,2 %     |
| Factorización (BPR)     | 0,01    | 0,148         | 48,4 %     |
| **Factorización (BPR)** | **0,1** | 0,602         | **58,4 %** |

Nota. Elaboración propia con datos simulados. Evidencia: `src/probar_factorizacion.py`.

Con λ = 0,1 la factorización llega prácticamente al máximo (58,4 % frente a 59 %): **el código aprende cuando hay algo que aprender**. La tabla deja una segunda lección: con poca regularización el modelo memoriza el entrenamiento (pérdida casi 0) y acierta mucho menos. Con solo 2 o 3 interacciones por usuario hace falta regularizar fuerte, y por eso la búsqueda de configuraciones con los datos reales usó λ entre 0,01 y 1.

### Ajuste de la factorización {#sec-m3-ajuste-mf}

Probamos 9 configuraciones (dimensión $d \in \{8, 16, 32\}$ × regularización $\lambda \in \{0{,}01;\ 0{,}1;\ 1\}$), cada una con 3 semillas: 27 corridas que tardaron 23 segundos en total. Cada corrida entrena hasta 200 épocas con Adam [@kingma2015] (tasa 0,01, un negativo por cada positivo) y para cuando el NDCG@10 en validación no mejora en 10 épocas. La @tbl-m3-configuraciones-probadas muestra los resultados.

Tabla: Configuraciones probadas (media de 3 semillas, validación con 326 usuarios) {#tbl-m3-configuraciones-probadas}

| d     | λ     | NDCG@10 | HitRate@10 | Mejor época (mediana) | Parámetros |
|-------|-------|---------|------------|-----------------------|------------|
| 16    | 0,01  | 0,95 %  | 1,94 %     | 5                     | 31 984     |
| **8** | **1** | 0,91 %  | 1,64 %     | 7                     | 15 992     |
| 16    | 0,1   | 0,90 %  | 2,15 %     | 4                     | 31 984     |
| 16    | 1     | 0,87 %  | 1,84 %     | 2                     | 31 984     |
| 32    | 1     | 0,76 %  | 1,23 %     | 4                     | 63 968     |
| 8     | 0,1   | 0,68 %  | 1,33 %     | 3                     | 15 992     |
| 8     | 0,01  | 0,63 %  | 1,74 %     | 5                     | 15 992     |
| 32    | 0,01  | 0,62 %  | 1,23 %     | 3                     | 63 968     |
| 32    | 0,1   | 0,52 %  | 1,02 %     | 2                     | 63 968     |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea4/RESUMEN_factorizacion.md`. En negrita, la configuración elegida.

Las mejores épocas son muy tempranas (entre 2 y 7), indicio de que la parada temprana sigue al ruido y no a un aprendizaje real. Ninguna configuración supera al azar en validación: la mejor acierta 6 de 326 casos cuando el azar acertaría 3,3 (prueba binomial unilateral; H₀: acierta con la probabilidad del azar, ≈ 1 %; H₁: acierta más; p-valor = 0,11), y ese p-valor es incluso optimista, porque la misma validación se usó para escoger la época. Por eso, en lugar de quedarnos con la que más brilló por suerte, aplicamos la regla fijada de antemano: elegir la más simple, **d = 8 y λ = 1**, entrenada durante 7 épocas (la mediana de sus mejores épocas).

### Resultados {#sec-m3-resultados-ref}

Con la configuración elegida, cada modelo se entrenó con entrenamiento + validación y se midió una sola vez en prueba, con 30 semillas. La @tbl-m3-modelos-referencia-prueba y la @fig-m3-aciertos-cobertura-modelos muestran los resultados.

Tabla: Modelos de referencia en prueba (606 usuarios, 30 semillas, K = 10) {#tbl-m3-modelos-referencia-prueba}

| Modelo | HitRate@10 | IC 95 % entre semillas | NDCG@10 | Cobertura@10 | Aciertos / esperados por azar | p-valor vs. azar | Parámetros entrenables | Lugar@3 (azar 60 %) | Lugar@1 (azar 20 %) |
|----|----|----|----|----|----|----|----|----|----|
| Azar | 0,91 % | 0,77–1,06 | 0,42 % | 99,7 % | 6 / 6,1 | 0,57 | 0 | 59,7 % | 19,3 % |
| Popularidad | 1,16 % | 1,07–1,24 | 0,46 % | 1,6 % | 7 / 6,1 | 0,41 | 0 | 58,1 % | 16,1 % |
| Factorización (BPR) | 0,94 % | 0,83–1,06 | 0,43 % | 17,4 % | 5,7 / 6,1 | 0,57 | 15 992 | 60,4 % | 20,4 % |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea4/RESUMEN.md` y `RESUMEN_factorizacion.md`. p-valor: prueba binomial unilateral (H₀: el modelo acierta con la probabilidad del azar; H₁: acierta más). Recall@10 = HitRate@10 y Precision@10 = HitRate@10 / 10. Lugar@3 y Lugar@1: HitRate@3 y HitRate@1 por lugar (media de 30 semillas).

![Aciertos y cobertura de los modelos de referencia](modulo3_recomendacion/figures/tarea4_referencias.png){#fig-m3-aciertos-cobertura-modelos}

Nota. Elaboración propia a partir de @mehra2024. Banda gris: 95 % de los aciertos que produciría el azar con 606 usuarios (distribución binomial). Regenerable con `src/figuras_tarea4.py`.

**Ningún modelo de referencia acierta más que el azar.** En la @fig-m3-aciertos-cobertura-modelos, las tres líneas quedan dentro de la banda gris para todos los K. En la @tbl-m3-modelos-referencia-prueba, la popularidad acierta 7 de 606 casos y la factorización 5,7 en promedio, cuando el azar acertaría 6,1; ningún p-valor se acerca a 0,05. Dicho de otra forma: de los 469 casos en los que acertar era posible (@tbl-m3-casos-acertar-es), los modelos aciertan unos 6, los mismos que el azar. Por lugar ocurre lo mismo: ninguno supera el 60 % ni el 20 % del azar (pruebas binomiales con corrección de Bonferroni, m = 2; todos los p-valores corregidos son mayores que 0,4). La popularidad queda incluso un poco por debajo, porque ordena los lugares según su ID más popular (uno de Jaipur City, con 6 interacciones) y pone primero a Jaipur City, que resulta ser el lugar menos frecuente entre los destinos escondidos de prueba (16,2 %). Comparadas entre sí con una prueba pareada por usuario (permutación de signos sobre los mismos 606 usuarios), la factorización y la popularidad tampoco se distinguen (p-valor = 0,57).

**Una trampa al leer la @tbl-m3-modelos-referencia-prueba.** Los intervalos entre semillas del azar (0,77–1,06) y de la popularidad (1,07–1,24) no se solapan, y parecería que la popularidad gana. Pero esos intervalos solo miden cuánto cambia el resultado al cambiar la semilla, que en la popularidad solo decide los desempates. No tienen en cuenta que los 606 usuarios son una muestra: con 606 casos, el error por muestreo es de unos 0,40 puntos porcentuales, más que la diferencia entre los dos modelos (0,25). Por eso toda comparación entre modelos se acompaña de una prueba que trata a los usuarios como muestra.

**Lo que sí los distingue es la cobertura.** La popularidad recomienda a todos casi los mismos 16 destinos (1,6 % del catálogo) y el azar cubre prácticamente todo. La factorización cubre el 17,4 %, pero no porque reparta mejor: la regularización fuerte encoge más los vectores de los destinos que más aparecen al entrenar, así que el 71 % de su top-10 son destinos que nunca vio (frente al 24,5 % del catálogo; `src/diagnostico_factorizacion.py`). Para el negocio, recomendar por popularidad concentraría la demanda en unas pocas rutas sin acertar más; es un insumo para la pregunta de negocio 2.

**Conclusión de la tarea 4.** Ninguna referencia supera al azar. Como la prueba con datos simulados mostró que el código aprende cuando los datos tienen una relación que permita predecir, la causa son los datos y no la implementación, lo que es coherente con el análisis descriptivo (tarea 2). La red neuronal de la tarea 5 tendrá que compararse contra estos tres modelos con las mismas pruebas, y su ventaja posible está en las variables de contenido, que no dependen de que haya caminos entre usuarios.

## Red de dos torres (tarea 5) {#sec-m3-dos-torres}

La red usa variables de contenido del usuario y del destino. Antes de diseñarla medimos qué puede aportar ese contenido con estos datos.

### Qué puede aportar el contenido {#sec-m3-contenido}

Tres hechos guían el diseño (evidencia: `results/tarea5_evidencia/`, generada por `src/evidencia_tarea5.py`):

- **Del destino, solo importa el lugar.** `Type`, `State` y `BestTimeToVisit` toman un único valor dentro de cada lugar, así que no dicen nada que el lugar no diga ya. Solo `Popularity` cambia entre IDs del mismo lugar, y no se relaciona con las interacciones (hipótesis 5, @tbl-m3-hipotesis-sobre-preferencias).
- **Del usuario, solo las preferencias permiten predecir algo.** La @tbl-m3-predice-lugar-destino muestra que, aprendiendo con unos usuarios y acertando con otros, las preferencias predicen el lugar mejor que el azar, aunque por poco; el perfil completo no, y volver a un lugar ya visitado ocurre lo mismo que al azar. Es la misma relación débil de la hipótesis 1 (@sec-m3-hipotesis), pero medida de otra forma: se calcula la regla con unos usuarios y se comprueba con otros, y así sí resulta significativa, incluso corrigiendo por los 3 predictores probados (p-valor corregido ≈ 0,03).
- **Saber el lugar no basta para acertar el ID.** Cada lugar tiene 200 IDs: un modelo que siempre adivinara el lugar del destino escondido llegaría apenas a un 5 % de HitRate@10 por ID.

Tabla: ¿Qué predice el lugar del destino escondido? (prueba, 606 usuarios) {#tbl-m3-predice-lugar-destino}

| Predictor del lugar | Aciertos | Acierto | Azar | p-valor |
|----|----|----|----|----|
| Preferencias → el lugar más frecuente de ese perfil | 145 | 23,9 % | 20,0 % | 0,010 |
| Perfil completo (36 combinaciones) → el lugar más frecuente | 121 | 20,0 % | 20,0 % | 0,52 |
| Historial: el lugar escondido es uno que ya visitó | 195 | 32,2 % | 32,4 % | 0,56 |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea5_evidencia/tabla_04.csv`. El lugar más frecuente de cada perfil se calcula con entrenamiento + validación y se comprueba en prueba. p-valor: binomial unilateral (H₁: acierta más que el azar). Los p-valores no están corregidos; con Bonferroni por los 3 predictores (m = 3), el de las preferencias queda en ≈ 0,03. En la fila del historial, el azar depende de cuántos lugares distintos ya visitó cada usuario; el 33,8 % de la @sec-m3-caso-uso mide lo mismo con una partición exploratoria distinta, por eso no coincide exactamente.

Por el tercer punto, una red que aprendiera la relación de las preferencias apenas se notaría por ID (alrededor de 0,239 × 5 % ≈ 1,2 % frente al 1,0 % del azar). Por eso, **antes de entrenar la red**, fijamos las métricas por lugar de la @sec-m3-modelos-ref como las principales (HitRate@3 por lugar, que es lo que ve el cliente; azar 60 %), con corrección de Bonferroni para las dos métricas por lugar, y las aplicamos igual a todos los modelos.

### Arquitectura y justificación {#sec-m3-arquitectura}

**Dos torres.** Una torre convierte las variables del usuario en un vector $\mathbf u \in \mathbb R^d$; la otra convierte las del destino en un vector $\mathbf v \in \mathbb R^d$; el puntaje es $s = \mathbf u^\top \mathbf v$. Elegimos esta arquitectura por dos razones: la app debe recomendar a un perfil nuevo que no tiene ID, y la torre del usuario solo necesita sus variables; y no depende de que haya conexiones entre usuarios, que es lo que hizo fallar a KNN y a la factorización.

- **Torre del usuario:** las 5 casillas de preferencias → capa oculta de 16 neuronas (ReLU) → $\mathbf u$. En el ajuste probamos también el perfil completo (preferencias, género, adultos y niños).
- **Torre del destino:** un embedding del lugar (5 valores) junto con `Popularity` estandarizada → capa oculta de 16 neuronas (ReLU) → $\mathbf v$. No usa el ID, así que puede puntuar también los IDs que nadie tocó al aprender.

La @fig-m3-arquitectura-red-dos muestra la arquitectura elegida en el ajuste (@sec-m3-ajuste-red), con los parámetros de cada capa.

![Arquitectura de la red de dos torres elegida](modulo3_recomendacion/figures/comun_arquitectura.png){#fig-m3-arquitectura-red-dos}

Nota. Elaboración propia. Regenerable con `src/figuras_comunes.py`, que comprueba que la suma de parámetros coincide con la del modelo guardado.

**Dimensión $d \in \{2, 4, 8\}$.** Solo hay 3 perfiles de preferencias y 5 lugares: la tabla perfil × lugar tiene a lo sumo rango 3, así que unas pocas dimensiones bastan para representar cualquier relación entre ellos, y más dimensiones solo darían capacidad para sobreajustar.

**Negativos.** Para cada interacción observada se toman $k \in \{1, 4\}$ destinos que el usuario no tiene, al azar y con la misma probabilidad entre los 1000 IDs. Muestrear según la popularidad, la alternativa habitual, daría prácticamente lo mismo, porque el catálogo es parejo (@sec-m3-concentracion).

**Pérdida.** Comparamos dos, cada una derivada de un modelo probabilístico (@sec-m3-perdidas): **BCE con negativos**, que trata cada par (usuario, destino) como una moneda «visitó / no visitó», y **BPR**, que modela la probabilidad de preferir el destino visitado sobre uno no visitado.

BCE intenta acertar cada par por separado; BPR solo pide ordenar bien. Las dos entran en el ajuste. El resto se fija: Adam con tasa 0,01 y decaimiento de pesos 10⁻⁴, lotes de 256 y hasta 200 épocas, con parada cuando HitRate@3 por lugar en validación no mejora en 10 épocas.

### Prueba con datos simulados {#sec-m3-simulados-red}

Como con la factorización (@sec-m3-simulados-mf), antes de usar la red con los datos reales comprobamos que aprende cuando la relación existe. Simulamos interacciones con los mismos usuarios, las mismas cantidades y la misma partición, pero haciendo que cada interacción vaya, con probabilidad 0,9, a un lugar de uno de los dos tipos que el usuario dice preferir. Lo mejor posible es entonces un HitRate@3 por lugar de ≈ 96 % y un HitRate@1 de ≈ 47 %. La red (d = 4, 348 parámetros) logró **95,5 % y 48,2 %** tanto con BCE como con BPR (`src/probar_dos_torres.py`): el código aprende la relación cuando está en los datos.

### Ajuste {#sec-m3-ajuste-red}

Probamos 24 configuraciones ($d$ × pérdida × negativos × variables del usuario), cada una con 3 semillas: 72 corridas en 64 segundos. La @tbl-m3-hitrate-3-lugar resume el efecto de cada opción.

Tabla: HitRate@3 por lugar en validación según cada opción (media de las corridas; azar 60 %) {#tbl-m3-hitrate-3-lugar}

| Opción | Valores probados | HitRate@3 por lugar |
|----|----|----|
| Dimensión $d$ | 2 · 4 · 8 | 63,1 % · 63,7 % · 63,0 % |
| Pérdida | BCE · BPR | 63,4 % · 63,2 % |
| Negativos por interacción | 1 · 4 | 63,6 % · 62,9 % |
| Variables del usuario | solo preferencias · perfil completo | 63,8 % · 62,8 % |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea5/RESUMEN.md` (las 24 configuraciones). Validación: 326 usuarios.

Las diferencias entre opciones son pequeñas, del tamaño del ruido. Lo más consistente es que **solo preferencias** supera al perfil completo, como anticipaba la @tbl-m3-predice-lugar-destino. Las tres mejores configuraciones empatan en 65,2 % y todas usan $d = 2$ y solo preferencias; por el orden de la tabla quedó elegida **$d = 2$, BCE, 1 negativo y solo preferencias**, entrenada 8 épocas, con 238 parámetros entrenables. En validación superaba al azar: 213 de 326 frente a 195,6 esperados (prueba binomial unilateral; H₀: su lugar escondido queda entre los 3 primeros con la probabilidad del azar, 60 %; H₁: con más; p-valor = 0,027).

La @fig-m3-busqueda-hiperparametros-factorizacion muestra la búsqueda completa de las dos familias y la @fig-m3-curvas-aprendizaje-configuraciones, cómo aprenden las configuraciones elegidas cuando se entrenan 60 épocas sin parar antes.

![Búsqueda de hiperparámetros de la factorización y de la red](modulo3_recomendacion/figures/comun_busqueda.png){#fig-m3-busqueda-hiperparametros-factorizacion}

Nota. Elaboración propia a partir de @mehra2024. Validación, 326 usuarios, 3 semillas por configuración. Regenerable con `src/figuras_comunes.py`.

![Curvas de aprendizaje de las configuraciones elegidas](modulo3_recomendacion/figures/comun_curvas.png){#fig-m3-curvas-aprendizaje-configuraciones}

Nota. Elaboración propia a partir de @mehra2024. Media y rango de 3 semillas; la línea vertical discontinua marca dónde actuó la parada temprana (épocas usadas en el modelo final). Regenerable con `src/figuras_comunes.py`.

Las curvas confirman lo que dicen las tablas. Las pérdidas terminan en ln 2 ≈ 0,693, que es la pérdida de adivinar con una moneda al aire. En la factorización, la de entrenamiento y la de validación bajan juntas hasta ese valor y se quedan ahí: la regularización fuerte (λ = 1) encoge sus vectores hasta casi cero, de modo que todos sus puntajes quedan cerca de 0 (@sec-m3-resultados-ref); no aprende, pero tampoco sobreajusta. En la red, la pérdida de entrenamiento baja despacio mientras la de validación se queda en ln 2 y sube después de la época 45: es la señal del sobreajuste, el modelo empieza a memorizar el entrenamiento y empeora con usuarios que no vio. La parada temprana actuó mucho antes (época 8). Las métricas de validación oscilan sin una tendencia clara, que es lo esperable cuando casi no hay relación que aprender; el pico de la red alrededor de la época 10 es el que eligió la parada temprana y, como mostró la @sec-m3-resultados-red, no se sostuvo en prueba.

### Resultados {#sec-m3-resultados-red}

La @tbl-m3-red-dos-torres compara la red con las tres referencias en prueba, con la misma partición, el mismo evaluador y 30 semillas.

Tabla: Red de dos torres frente a las referencias (prueba, 606 usuarios, 30 semillas) {#tbl-m3-red-dos-torres}

| Modelo | Lugar@3 (azar 60 %) | Lugar@1 (azar 20 %) | HitRate@10 | NDCG@10 | Cobertura@10 | Parámetros entrenables |
|----|----|----|----|----|----|----|
| Azar | 59,7 % | 19,3 % | 0,91 % | 0,42 % | 99,7 % | 0 |
| Popularidad | 58,1 % | 16,1 % | 1,16 % | 0,46 % | 1,6 % | 0 |
| Factorización (BPR) | 60,4 % | 20,4 % | 0,94 % | 0,43 % | 17,4 % | 15 992 |
| **Red de dos torres** | **61,8 %** | **22,2 %** | 1,11 % | 0,52 % | 2,5 % | 238 |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea5/RESUMEN.md` y las de la @tbl-m3-modelos-referencia-prueba.

La red es la que más se aleja del azar en las dos métricas por lugar, pero por poco: en la métrica principal acierta 375 de 606 casos cuando el azar acertaría 363,6 (p-valor corregido = 0,37), y en HitRate@1 por lugar, 134 frente a 121,2 (p-valor corregido = 0,21). Por ID tampoco se distingue del azar (7 aciertos frente a 6,1; p-valor = 0,41). Frente a la factorización, la diferencia pareada en Lugar@3 es de +1,4 puntos (p-valor = 0,20). **No hay evidencia suficiente para afirmar que la red supera al azar**, aunque va en la dirección que predecía la @tbl-m3-predice-lugar-destino. Su cobertura es baja (2,5 %): con solo 3 perfiles de preferencias, recomienda casi lo mismo a todos los usuarios del mismo perfil.

El enunciado pide además la variabilidad de las 30 semillas (@tbl-m3-resultados-30-semillas) y el presupuesto de búsqueda de cada familia de modelos (@tbl-m3-presupuesto-busqueda-complejidad).

Tabla: Resultados de las 30 semillas en prueba: media ± desviación estándar (mínimo–máximo), en % {#tbl-m3-resultados-30-semillas}

| Modelo | Lugar@3 (azar 60 %) | Lugar@1 (azar 20 %) | HitRate@10 | NDCG@10 |
|----|----|----|----|----|
| Azar | 59,7 ± 2,0 (56,1–63,7) | 19,3 ± 1,7 (14,2–21,6) | 0,91 ± 0,38 (0,33–1,49) | 0,42 ± 0,20 (0,10–0,74) |
| Popularidad | 58,1 ± 1,8 (54,3–61,6) | 16,1 ± 0,1 (16,0–16,3) | 1,16 ± 0,22 (0,50–1,65) | 0,46 ± 0,09 (0,19–0,62) |
| Factorización (BPR) | 60,5 ± 2,4 (55,3–64,7) | 20,4 ± 1,3 (18,2–24,6) | 0,94 ± 0,31 (0,17–1,49) | 0,43 ± 0,16 (0,05–0,73) |
| Red de dos torres | 61,8 ± 2,5 (55,6–66,5) | 22,2 ± 2,6 (17,3–25,7) | 1,11 ± 0,27 (0,66–1,82) | 0,52 ± 0,17 (0,29–0,86) |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/experimentos/completo/final_resumen.csv`, generado con `python -m modulo3_recomendacion.src.train --config modulo3_recomendacion/configs/completo.yaml`.

Entre semillas, la métrica principal de cada modelo varía unos 2 a 2,5 puntos, lo mismo que separa a la red del azar, y los rangos de los cuatro modelos se solapan. En la popularidad la semilla solo decide los desempates, por eso su Lugar@1 casi no cambia.

Tabla: Presupuesto de búsqueda y complejidad de cada modelo {#tbl-m3-presupuesto-busqueda-complejidad}

| Modelo | Configuraciones probadas | Corridas de ajuste (× 3 semillas) | Tiempo de ajuste | Tiempo por entrenamiento final | Parámetros entrenables |
|----|----|----|----|----|----|
| Azar | 1 (sin hiperparámetros) | 0 | 0 s | ≈ 0 s | 0 |
| Popularidad | 1 (sin hiperparámetros) | 0 | 0 s | ≈ 0 s | 0 |
| Factorización (BPR) | 9 ($d$ × λ) | 27 | 23 s | 0,03 s | 15 992 |
| Red de dos torres | 24 ($d$ × pérdida × negativos × variables) | 72 | 64 s | 0,1 s | 238 |

Nota. Elaboración propia. Evidencia: `results/tarea4/RESUMEN_factorizacion.md` y `results/tarea5/RESUMEN.md`. CPU de un portátil, un hilo; los tiempos varían unos segundos entre ejecuciones.

La red tuvo el mayor presupuesto de búsqueda: 24 configuraciones frente a 9 de la factorización y una sola de las referencias sin hiperparámetros. Si hubiera ganado, habría que matizarlo por esa ventaja; como no supera al azar, el presupuesto refuerza la conclusión. Todo el ajuste de los cuatro modelos tarda menos de dos minutos, así que el costo de cómputo no es una razón para preferir uno u otro.

**La maldición del ganador.** En validación, la red elegida «superaba al azar» (p-valor = 0,027), y en prueba no se confirma. No es una contradicción: esa configuración era la mejor de 24 medidas sobre los mismos 326 usuarios, y la parada temprana también usó esa validación, así que su resultado allí estaba inflado por la propia selección. Por eso la prueba se mira una sola vez y es la que manda.

**Conclusión de la tarea 5.** La red de dos torres con preferencias es la que mejor se ajusta a lo que hay en los datos y la única que personaliza la recomendación para un perfil nuevo, pero su ventaja sobre el azar es demasiado pequeña para afirmarse con 606 usuarios. Como la prueba con datos simulados mostró que la red aprende cuando la relación existe, el límite está en los datos: en ellos, lo único que permite predecir el lugar es una relación débil con las preferencias.

## Evaluación (tarea 6) {#sec-m3-evaluacion}

Precision, Recall, NDCG y cobertura de los cuatro modelos ya están en las Tablas -@tbl-m3-modelos-referencia-prueba y -@tbl-m3-red-dos-torres. Aquí se completa la evaluación: cómo les va según cuántas interacciones tiene el usuario, cuánto varían entre semillas, cómo se ven sus recomendaciones y qué aprendieron sus embeddings. Todo se calcula en prueba (606 usuarios) con 30 semillas.

![Precision, Recall y NDCG en función de K para los cuatro modelos](modulo3_recomendacion/figures/tarea6_metricas_k.png){#fig-m3-precision-recall-ndcg}

Nota. Elaboración propia a partir de @mehra2024. Regenerable con `src/figura_metricas_k.py`. Azar teórico: Recall@K = K/1000, Precision@K = 1/1000 y NDCG@K = (1/1000)·Σ 1/log₂(r + 1) para r = 1…K.

La @fig-m3-precision-recall-ndcg muestra las tres métricas que pide el enunciado en función de K. Los cuatro modelos siguen la curva del azar. Las diferencias que se ven en Precision con K pequeño parecen grandes por la escala, pero son de uno o dos aciertos entre 606 usuarios (por ejemplo, Precision@1 = 0,1 % equivale a acertar a 0,6 usuarios), del tamaño del ruido; las pruebas de las Tablas -@tbl-m3-modelos-referencia-prueba y -@tbl-m3-red-dos-torres confirman que ningún modelo se distingue del azar por ID.

### Usuarios con pocas y con muchas interacciones {#sec-m3-grupos}

Separamos a los usuarios según cuántas interacciones tienen para aprender: **pocas** (1; 280 usuarios) y **muchas** (2 o más; 326 usuarios). La @tbl-m3-desempeno-numero-interacciones muestra el resultado.

Tabla: Desempeño según el número de interacciones del usuario (prueba, media de 30 semillas) {#tbl-m3-desempeno-numero-interacciones}

| Modelo | Lugar@3, pocas | Lugar@3, muchas | Lugar@1, pocas | Lugar@1, muchas | HitRate@10, pocas | HitRate@10, muchas |
|----|----|----|----|----|----|----|
| Azar | 60,2 % | 59,2 % | 19,9 % | 18,8 % | 1,08 % | 0,77 % |
| Popularidad | 57,5 % | 58,6 % | 14,3 % | 17,7 % | 0,96 % | 1,32 % |
| Factorización (BPR) | 59,7 % | 61,1 % | 20,0 % | 20,6 % | 0,81 % | 1,05 % |
| Red de dos torres | 63,4 % | 60,5 % | 23,8 % | 20,8 % | 0,99 % | 1,22 % |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea6/RESUMEN.md`. Azar: 60 % en Lugar@3, 20 % en Lugar@1 y ≈ 1 % en HitRate@10, en ambos grupos.

En ningún grupo hay un modelo que supere al azar (pruebas binomiales contra el 60 %; el p-valor más bajo, sin corregir, es 0,12, el de la red con pocas interacciones). La red rinde algo mejor con pocas interacciones que con muchas, pero la diferencia (2,9 puntos) no es significativa (p-valor = 0,46). Tiene sentido: la red solo usa las preferencias, no el historial, así que tener más interacciones no le da más información.

### Variación entre las 30 semillas {#sec-m3-semillas}

La @fig-m3-resultados-30-semillas muestra cuánto cambia cada métrica al repetir el entrenamiento con 30 semillas distintas.

![Resultados de las 30 semillas por modelo](modulo3_recomendacion/figures/tarea6_semillas.png){#fig-m3-resultados-30-semillas}

Nota. Elaboración propia a partir de @mehra2024. Regenerable con `src/evaluar_tarea6.py`.

La red tiene la mediana más alta en la métrica principal, pero todas las cajas cruzan la línea del azar. Además, las cajas solo muestran la variación entre semillas, con los mismos 606 usuarios siempre; no incluyen la incertidumbre de que esos usuarios son una muestra, que es la que miden las pruebas de las Tablas -@tbl-m3-modelos-referencia-prueba y -@tbl-m3-red-dos-torres (hallazgo 7, @sec-m3-caceria).

### Usuarios de ejemplo {#sec-m3-ejemplos}

La @tbl-m3-recomendaciones-red-cinco muestra qué le recomendaría la red guardada (la que usa la app) a cinco usuarios de prueba con perfiles distintos, elegidos con reglas fijas: el de menor ID de cada perfil de preferencias sin niños, el de menor ID que viaja con niños y el que más interacciones tiene para aprender.

Tabla: Recomendaciones de la red para cinco usuarios de prueba {#tbl-m3-recomendaciones-red-cinco}

| Usuario | Perfil | Historial (lo aprendido) | La red le recomienda | Lugar escondido | ¿Acierta? |
|----|----|----|----|----|----|
| 1 | Beaches, Historical; mujer; 1 adulto, sin niños | Goa Beaches | Goa Beaches (¿vuelves?), Taj Mahal, Jaipur City | Taj Mahal | sí |
| 3 | City, Historical; mujer; 2 adultos, sin niños | Taj Mahal | Kerala Backwaters, Leh Ladakh, Jaipur City | Kerala Backwaters | sí |
| 20 | Nature, Adventure; mujer; 2 adultos, sin niños | Kerala (2), Taj Mahal (3), Jaipur City | Kerala Backwaters (¿vuelves?), Leh Ladakh, Jaipur City (¿vuelves?) | Kerala Backwaters | sí |
| 2 | Nature, Adventure; hombre; 2 adultos, 2 niños | Leh Ladakh, Goa Beaches | Kerala Backwaters, Leh Ladakh (¿vuelves?), Jaipur City | Goa Beaches | no |
| 234 | City, Historical; hombre; 1 adulto, sin niños | Kerala (2), Leh Ladakh (2), Goa Beaches, Taj Mahal | Kerala Backwaters (¿vuelves?), Leh Ladakh (¿vuelves?), Jaipur City | Goa Beaches | no |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/tarea6/RESUMEN_ejemplos.md` (modelo `models/dos_torres.pt`). Entre paréntesis en el historial, el número de interacciones con ese lugar cuando hay más de una.

Acierta en 3 de 5, un número sin valor estadístico con tan pocos usuarios; los ejemplos sirven para ver cómo se comporta la red. Como solo usa las preferencias, recomienda lo mismo a todos los usuarios de un mismo perfil (salvo los IDs que cada uno ya tiene): a los perfiles «Beaches, Historical» les pone primero Goa y el Taj Mahal, y a «Nature, Adventure», Kerala y Leh Ladakh, lo que coincide con lo que dicen preferir. A «City, Historical», en cambio, le pone primero Kerala y deja al Taj Mahal entre los últimos, porque en los datos de entrenamiento ese perfil fue más a Kerala (21,6 %) que al Taj Mahal (18,5 %): **la red sigue a los datos, no a lo que el usuario dice preferir**.

### Embeddings de destinos {#sec-m3-embeddings}

La @fig-m3-embeddings-destinos-red muestra los vectores que cada modelo aprendió para los 1000 destinos.

![Embeddings de los destinos en la red y en la factorización](modulo3_recomendacion/figures/tarea6_embeddings.png){#fig-m3-embeddings-destinos-red}

Nota. Elaboración propia a partir de @mehra2024. Regenerable con `src/ejemplos_embeddings.py`.

**Red (izquierda).** Como la red elegida usa $d = 2$, sus vectores ya están en dos dimensiones y se grafican sin proyectar. Cada lugar forma una curva, y `Popularity` mueve cada ID a lo largo de ella. Esta separación por lugar es por diseño, porque la torre del destino solo recibe el lugar y `Popularity`; no es algo que la red haya descubierto. Las flechas son los vectores de los tres perfiles: el puntaje de un destino es el producto punto con la flecha, así que un perfil prefiere los destinos que quedan en su dirección.

**Factorización (derecha).** Sus vectores tienen 8 dimensiones y se proyectan con t-SNE [@vandermaaten2008]. No aparece ninguna agrupación por lugar: los destinos de los cinco lugares se mezclan en una sola nube. Es coherente con que no encontró ninguna relación en los datos (@sec-m3-referencias).

## Preguntas de negocio {#sec-m3-negocio}

Las tres respuestas se calculan con `src/preguntas_negocio.py` (evidencia: `results/negocio/RESUMEN.md`). Como los datos casi no tienen relaciones que permitan predecir, las diferencias son pequeñas; lo que sí cambia mucho entre modelos es cómo reparten a los clientes.

### ¿Qué recomendar a un cliente nuevo? {#sec-m3-nuevos}

Es como un mesero que atiende a alguien que entra por primera vez: puede recomendarle «lo que más se pide» o preguntarle qué le gusta. Para comparar esas estrategias simulamos que los 606 usuarios de prueba eran nuevos: los repartimos en 5 grupos y, para cada grupo, **borramos todo su historial del entrenamiento**, de modo que el modelo nunca los vio y solo conoce lo que pondrían en el formulario de la app. Luego miramos si el lugar al que realmente fueron aparece entre los recomendados (@tbl-m3-estrategias-clientes-nuevos).

Tabla: Estrategias para clientes nuevos (606 usuarios simulados como nuevos, 30 semillas) {#tbl-m3-estrategias-clientes-nuevos}

| Estrategia | Su lugar está entre los 3 recomendados (azar 60 %) | p-valor corregido | …y es el primero (azar 20 %) | p-valor corregido |
|----|----|----|----|----|
| Azar | 60,1 % | 1,00 | 19,8 % | 1,00 |
| Popularidad: «lo que más se pide» | 58,9 % | 1,00 | 17,7 % | 1,00 |
| **Regla: «lo que más visita la gente con tus gustos»** | 60,7 % | 0,75 | **24,6 %** | **0,007** |
| Red de dos torres (solo preferencias) | 61,5 % | 0,46 | 21,9 % | 0,25 |

Nota. Elaboración propia a partir de @mehra2024. Prueba binomial unilateral para cada estrategia y cada columna. H₀: la estrategia acierta con la probabilidad del azar (60 % entre los 3; 20 % el primero). H₁: acierta más. p-valor corregido con Bonferroni (m = 2, una prueba por columna).

**Respuesta: recomendarle según sus preferencias, no lo más popular.** La regla «lo que más visita la gente con tus gustos» acierta el primer lugar 1 de cada 4 veces, frente a 1 de cada 5 del azar, y esa diferencia es real: acierta a 149 de los 606 clientes cuando el azar acertaría a 121, y si en verdad acertara como el azar (H₀), sería muy raro acertar tantas veces (p-valor corregido = 0,007; H₁: acierta más que el azar). Es la misma relación débil entre preferencias y lugar de las secciones -@sec-m3-hipotesis y -@sec-m3-contenido. En los 3 lugares que ve el cliente, en cambio, ninguna estrategia se distingue del azar: con solo 5 lugares, 3 ya cubren el 60 %. La popularidad es la peor opción, porque le pone a todos Jaipur City primero.

### ¿Las recomendaciones amontonan a los clientes? {#sec-m3-amontonan}

Si una agencia le dice a todo el mundo «vaya a Jaipur», los vuelos y hoteles de Jaipur se llenan y los demás quedan vacíos. Para medirlo contamos qué porcentaje de los 606 clientes recibiría cada lugar como primera recomendación y lo comparamos con la demanda actual, que es de alrededor del 20 % por lugar (@tbl-m3-concentracion-recomendaciones y @fig-m3-concentracion-recomendaciones-capacidad).

Tabla: Concentración de las recomendaciones (prueba, 606 usuarios, 30 semillas) {#tbl-m3-concentracion-recomendaciones}

| Modelo | Lugar que más clientes recibirían primero | Capacidad que necesitaría esa ruta | Gini de las recomendaciones (por ID) |
|----|----|----|----|
| Azar | todos ≈ 20 % | ×1,0 | 0,04 |
| **Popularidad** | **Jaipur City: 99,5 %** | **×5,0** | 0,99 |
| Factorización (BPR) | Jaipur City: 22,1 % | ×1,1 | 0,58 |
| Red de dos torres | Kerala Backwaters: 34,1 % (y Leh Ladakh 28,6 %) | ×1,7 | 0,92 |

Nota. Elaboración propia a partir de @mehra2024. Capacidad = % de clientes que reciben ese lugar primero / 20 %. Gini: 0 = las recomendaciones se reparten parejo entre los 1000 IDs; 1 = todas van a uno.

![Concentración de las recomendaciones y capacidad necesaria por ruta](modulo3_recomendacion/figures/negocio_concentracion.png){#fig-m3-concentracion-recomendaciones-capacidad}

Nota. Elaboración propia a partir de @mehra2024. Regenerable con `src/preguntas_negocio.py`.

**Respuesta: sí, la popularidad muchísimo y la red bastante.** Si la empresa siguiera la recomendación por popularidad, prácticamente todos los clientes irían primero a Jaipur City: esa ruta necesitaría 5 veces su capacidad actual y las demás quedarían casi vacías. La red concentra menos, pero manda a un tercio de los clientes a Kerala (un 70 % más de cupos) y casi deja de recomendar Jaipur (5,6 %), porque recomienda lo mismo a todos los clientes de un mismo perfil. La factorización parece repartir bien, pero no por buenas razones (@sec-m3-resultados-ref). En la práctica, antes de seguir cualquiera de estas recomendaciones habría que ponerles un límite por ruta, por ejemplo no enviar a un lugar más clientes de los que caben.

### Si solo pudiéramos promocionar un destino este mes, ¿a quién y cuántos irían? {#sec-m3-campana}

No se le muestra el anuncio de la playa a quien odia la playa: se le muestra a quien tiene más probabilidad de ir. Llamamos **conversión** a que un cliente que vio la promoción haga su próximo viaje a ese lugar; en adelante hablamos simplemente de **viajes**. Seguimos tres pasos:

- **Qué destino.** Estamos en noviembre. Según `BestTimeToVisit` están en temporada el Taj Mahal, Goa, Jaipur y Kerala; Leh Ladakh no (abril a junio).
- **A quién.** A los clientes a quienes la red guardada (la de la app) les recomienda ese lugar en primer lugar.
- **Cuántos.** Clientes del grupo × proporción de los viajes de ese grupo que fueron a ese lugar en los datos de entrenamiento. Después lo comprobamos en prueba.

La @tbl-m3-destinos-temporada-red muestra el resultado para los destinos en temporada que la red recomienda primero a algún grupo de clientes.

Tabla: Destinos en temporada que la red recomienda primero a algún grupo (999 clientes) {#tbl-m3-destinos-temporada-red}

| Destino | Grupo (perfil de preferencias) | Clientes | Tasa en entrenamiento | Viajes esperados | Si se mostrara a un grupo al azar | Comprobación en prueba (IC 95 %) |
|----|----|----|----|----|----|----|
| **Kerala Backwaters** | Nature, Adventure + City, Historical | 666 | 21,9 % | **≈ 146** | ≈ 133 | 25,8 % (21,8–30,3 %) |
| Goa Beaches | Beaches, Historical | 333 | 20,8 % | ≈ 69 | ≈ 65 | 16,9 % (12,4–22,6 %) |

Nota. Elaboración propia a partir de @mehra2024. Evidencia: `results/negocio/RESUMEN.md`. El Taj Mahal y Jaipur están en temporada, pero la red no los pone primero para ningún perfil. «Grupo al azar»: el mismo número de clientes con la tasa de todos los clientes (19,9 % para Kerala y 19,5 % para Goa).

**Respuesta: promocionar Kerala Backwaters a los clientes de los perfiles «Nature, Adventure» y «City, Historical».** Son 666 clientes y esperaríamos unos 146 viajes a Kerala, unos 13 más que si el anuncio se mostrara a 666 clientes al azar. En prueba se confirma: el 25,8 % de ese grupo fue a Kerala, y el intervalo de confianza (21,8–30,3 %) queda por encima del 20 %. Goa para «Beaches, Historical», en cambio, no se confirma en prueba (16,9 %).

**Supuestos.** (1) Un viaje cuenta si el próximo viaje del cliente es a ese lugar. (2) El anuncio no cambia lo que la gente haría de todos modos: estimamos quién tiene más propensión a ir, no cuántos viajes adicionales genera la campaña. (3) Cada cliente hace un viaje en el mes. (4) El público son los 999 clientes del conjunto. (5) Los datos son sintéticos, así que las cifras ilustran el método, no la demanda real.

## Discusión {#sec-m3-discusion}

### ¿Qué aportó la red frente a los modelos de referencia? {#sec-m3-aporte}

- **Métricas.** En prueba, ningún modelo supera al azar con evidencia suficiente. La red es la que más se aleja de él en las métricas por lugar (61,8 % frente a 60 % en Lugar@3; 22,2 % frente a 20 % en Lugar@1), pero la diferencia no es significativa (@tbl-m3-red-dos-torres); por ID, ninguno se distingue del azar (@fig-m3-precision-recall-ndcg).
- **Variabilidad entre semillas.** La métrica principal cambia 2 a 2,5 puntos de una semilla a otra, lo mismo que separa a la red del azar, y los rangos de los cuatro modelos se solapan (@tbl-m3-resultados-30-semillas y @fig-m3-resultados-30-semillas).
- **Costo de cómputo.** Despreciable para todos: el ajuste completo tarda menos de dos minutos (@tbl-m3-presupuesto-busqueda-complejidad). La red tiene 238 parámetros, 67 veces menos que la factorización.
- **Interpretabilidad.** La red es la más fácil de explicar: sus vectores se pueden dibujar sin proyectar y se lee directamente qué lugar prefiere cada perfil (@fig-m3-embeddings-destinos-red). Los vectores de la factorización no tienen estructura, y la popularidad es transparente pero no personaliza.
- **Negocio.** La red es la única que personaliza la recomendación para un cliente nuevo y funciona sin ID, que es lo que necesita la app. A cambio, concentra la demanda (Kerala recibiría 1,7 veces la actual; @sec-m3-amontonan), así que habría que ponerle límites por ruta. Una regla simple, «lo que más visita la gente con tus gustos», rinde igual o mejor con clientes nuevos (@sec-m3-nuevos).

**En resumen:** con estos datos la red no aporta una mejora demostrable en aciertos, porque los datos casi no contienen una relación que aprender (secciones -@sec-m3-sinteticos y -@sec-m3-descriptivo). Lo que sí aporta es la capacidad de recomendar a perfiles nuevos y una lectura clara de lo que aprendió. Con datos reales, en los que las preferencias sí guiaran los viajes, sería la arquitectura con más posibilidades: la prueba con datos simulados mostró que en ese caso alcanza casi el máximo posible (@sec-m3-simulados-red).

### Aprendizajes {#sec-m3-aprendizajes}

1.  **Mirar los datos antes de modelar.** El análisis descriptivo anticipó lo que todos los modelos confirmaron después: los datos son sintéticos y se comportan como un sorteo.
2.  **Comparar siempre contra el azar,** no solo entre modelos. Sin esa referencia, un HitRate de 1,1 % no dice nada.
3.  **Elegir la métrica que corresponde a la decisión de negocio y fijarla antes de entrenar.** Medir solo por ID habría ocultado la única relación que hay (por lugar); fijarla antes evita buscar la métrica que «salga bien».
4.  **Las semillas no bastan para comparar modelos.** La incertidumbre por la muestra de usuarios es mayor que la de las semillas; hacen falta pruebas que traten a los usuarios como muestra (hallazgo 7, @sec-m3-caceria).
5.  **Elegir entre muchas configuraciones infla el resultado de validación.** La red «superaba al azar» en validación y no en prueba: por eso la prueba se mira una sola vez.
6.  **Probar el código con datos de respuesta conocida** permite distinguir «los datos no tienen relación» de «el código tiene un error».
7.  **Con muy pocos datos por usuario, la regularización decide.** Sin ella los modelos memorizan; con demasiada aparecen efectos raros, como la cobertura engañosa de la factorización (hallazgo 8, @sec-m3-caceria).
8.  **La complejidad hay que justificarla.** Una regla de una línea igualó a la red con clientes nuevos.
9.  **Verificar todo lo que propone la IA.** Cifras, interpretaciones y referencias se comprobaron con scripts o fuentes primarias, y así aparecieron los 9 hallazgos de la @sec-m3-caceria.

## Fundamentación matemática {#sec-m3-fundamentacion}

Notación: $\mathcal U$ son los 999 usuarios y $\mathcal I$ los 1000 destinos; $\mathcal D^+$ es el conjunto de pares $(u, i)$ observados en lo aprendido; $\sigma(x) = 1/(1 + e^{-x})$ es la función sigmoide.

### Neurona, activaciones, retropropagación y optimizador {#sec-m3-fund-comun}

**Neurona artificial.** Una neurona recibe un vector $\mathbf x$, calcula una combinación lineal con sus pesos $\mathbf w$ y su sesgo $b$, y le aplica una función de activación $f$: $y = f(\mathbf w^\top \mathbf x + b)$. Una capa con $h$ neuronas es $\mathbf y = f(W\mathbf x + \mathbf b)$, con $W \in \mathbb R^{h \times n}$.

**Funciones de activación usadas.**

$$\mathrm{ReLU}(z) = \max(0, z), \quad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases} \qquad\qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)\,\bigl(1 - \sigma(z)\bigr).$$

ReLU va en la capa oculta de cada torre; la sigmoide convierte el puntaje $s$ en la probabilidad $\sigma(s)$ de la pérdida (@sec-m3-perdidas). Las capas de salida de las torres son lineales.

**Backpropagation.** Es la regla de la cadena aplicada desde la pérdida hacia atrás, capa por capa. En la torre del usuario, con $\mathbf z_1 = W_1 \mathbf x + \mathbf b_1$, $\mathbf a_1 = \mathrm{ReLU}(\mathbf z_1)$, $\mathbf u = W_2 \mathbf a_1 + \mathbf b_2$, $s = \mathbf u^\top \mathbf v$ y la pérdida BCE de un par $\mathcal L = -[y \ln \sigma(s) + (1-y) \ln(1 - \sigma(s))]$:

$$\frac{\partial \mathcal L}{\partial s} = \sigma(s) - y, \qquad \frac{\partial \mathcal L}{\partial \mathbf u} = (\sigma(s) - y)\,\mathbf v, \qquad \frac{\partial \mathcal L}{\partial W_2} = \frac{\partial \mathcal L}{\partial \mathbf u}\,\mathbf a_1^\top,$$

$$\frac{\partial \mathcal L}{\partial \mathbf z_1} = \left(W_2^\top \frac{\partial \mathcal L}{\partial \mathbf u}\right) \odot \mathrm{ReLU}'(\mathbf z_1), \qquad \frac{\partial \mathcal L}{\partial W_1} = \frac{\partial \mathcal L}{\partial \mathbf z_1}\,\mathbf x^\top .$$

La torre del destino es simétrica (con $\partial \mathcal L / \partial \mathbf v = (\sigma(s) - y)\,\mathbf u$), y el gradiente que llega a su entrada actualiza la fila del embedding del lugar correspondiente. Los gradientes se promedian sobre el lote. PyTorch los calcula automáticamente con `loss.backward()`.

**Optimizador Adam** [@kingma2015]. Con el gradiente $\mathbf g_t$ del paso $t$, Adam mantiene un promedio móvil del gradiente y de su cuadrado, corrige su sesgo inicial y da un paso de tamaño adaptado a cada parámetro:

$$\mathbf m_t = \beta_1 \mathbf m_{t-1} + (1 - \beta_1)\,\mathbf g_t, \quad \mathbf v_t = \beta_2 \mathbf v_{t-1} + (1 - \beta_2)\,\mathbf g_t^2, \quad \hat{\mathbf m}_t = \frac{\mathbf m_t}{1 - \beta_1^t}, \quad \hat{\mathbf v}_t = \frac{\mathbf v_t}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \eta\,\frac{\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t} + \epsilon}.$$

Usamos $\eta = 0{,}01$ y los valores por defecto de PyTorch, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ y $\epsilon = 10^{-8}$.

**Regularización.**

- **Penalización L2 / decaimiento de pesos.** Se suma $\lambda \lVert\theta\rVert^2$ a la pérdida, lo que equivale a una distribución previa normal sobre los parámetros (@sec-m3-perdidas). En la factorización se aplica por trío, a los vectores que intervienen ($\lambda$ entre 0,01 y 1). En la red se usa el `weight_decay` de Adam ($10^{-4}$), que suma $\lambda\theta$ al gradiente antes de calcular $\mathbf m_t$ y $\mathbf v_t$.
- **Parada temprana.** Después de cada época se mide la métrica en validación; si no mejora en 10 épocas seguidas, se detiene el entrenamiento y se recuperan los pesos de la mejor época. Las épocas así elegidas se fijan para el entrenamiento final (@fig-m3-curvas-aprendizaje-configuraciones).

### Factorización de matrices {#sec-m3-mf}

La matriz de interacciones $R \in \{0,1\}^{|\mathcal U| \times |\mathcal I|}$ se aproxima por el producto de dos matrices delgadas [@koren2009], $R \approx P Q^\top$, con $P \in \mathbb R^{|\mathcal U| \times d}$ y $Q \in \mathbb R^{|\mathcal I| \times d}$. Cada usuario tiene un vector $\mathbf p_u$ (fila de $P$), cada destino un vector $\mathbf q_i$, y el puntaje es

$$s_{ui} = \mathbf p_u^\top \mathbf q_i = \sum_{f=1}^{d} p_{uf}\, q_{if}, \qquad \text{parámetros: } (|\mathcal U| + |\mathcal I|)\,d = 1999\,d.$$

### Red de dos torres {#sec-m3-red}

Cada torre es una red con una capa oculta de $h = 16$ neuronas y activación ReLU. La del usuario recibe sus preferencias $\mathbf x_u \in \{0,1\}^5$; la del destino recibe el embedding de su lugar $\mathbf e_{\ell(i)} \in \mathbb R^{d}$ junto con su `Popularity` estandarizada $z_i$:

$$\mathbf u = W_2\,\mathrm{ReLU}(W_1 \mathbf x_u + \mathbf b_1) + \mathbf b_2, \qquad \mathbf v_i = V_2\,\mathrm{ReLU}\!\left(V_1 [\mathbf e_{\ell(i)};\, z_i] + \mathbf c_1\right) + \mathbf c_2, \qquad s_{ui} = \mathbf u^\top \mathbf v_i .$$

Con $d = 2$: $W_1 \in \mathbb R^{16 \times 5}$, $W_2 \in \mathbb R^{2 \times 16}$, $V_1 \in \mathbb R^{16 \times 3}$, $V_2 \in \mathbb R^{2 \times 16}$ y la tabla de embeddings de $5 \times 2$: 238 parámetros en total (@fig-m3-arquitectura-red-dos). La factorización es el caso particular en que cada torre es solo una tabla de vectores indexada por el ID.

### Derivación de las pérdidas {#sec-m3-perdidas}

**BCE con muestreo de negativos.** Se supone que cada par es una variable de Bernoulli: $y_{ui} = 1$ si el usuario interactuó con el destino, con $P(y_{ui} = 1) = \sigma(s_{ui})$. Como no observamos los «no», para cada par observado $(u, i) \in \mathcal D^+$ se toman $k$ destinos $j$ al azar que el usuario no tiene y se tratan como $y_{uj} = 0$ (conjunto $\mathcal D^-$). Suponiendo independencia, la verosimilitud es

$$\mathcal L(\theta) = \prod_{(u,i) \in \mathcal D^+} \sigma(s_{ui}) \prod_{(u,j) \in \mathcal D^-} \bigl(1 - \sigma(s_{uj})\bigr),$$

y maximizarla equivale a minimizar su logaritmo negativo, que es la entropía cruzada binaria:

$$-\ln \mathcal L(\theta) = -\sum_{(u,i) \in \mathcal D^+} \ln \sigma(s_{ui}) \;-\; \sum_{(u,j) \in \mathcal D^-} \ln\bigl(1 - \sigma(s_{uj})\bigr).$$

**BPR.** Se modela la preferencia por pares: la probabilidad de que el usuario $u$ prefiera el destino visitado $i$ sobre uno no visitado $j$ es $P(i \succ_u j) = \sigma(s_{ui} - s_{uj})$. Si además se pone sobre los parámetros una distribución previa normal, $\theta \sim \mathcal N(0, \sigma_\theta^2 I)$, el máximo a posteriori minimiza

$$-\ln p(\theta \mid \mathcal D) = -\sum_{(u,i,j)} \ln \sigma(s_{ui} - s_{uj}) \;+\; \lambda \lVert \theta \rVert^2 + \text{cte.}, \qquad \lambda = \frac{1}{2\sigma_\theta^2}.$$

El segundo término es la regularización de la factorización (@sec-m3-modelos-ref): pedir $\lambda$ grande equivale a creer de antemano que los vectores son pequeños [@rendle2009]. En la práctica, como en Rendle et al., el término se aplica en cada trío a los tres vectores que intervienen, $\lambda(\lVert\mathbf p_u\rVert^2 + \lVert\mathbf q_i\rVert^2 + \lVert\mathbf q_j\rVert^2)$; por eso un destino que aparece en muchos tríos se regulariza más, que es la causa del efecto descrito en la @sec-m3-resultados-ref. En la red, el decaimiento de pesos de Adam cumple el mismo papel. Si todos los puntajes quedan cerca de 0, $\sigma(s) \approx 1/2$ y cada término de las dos pérdidas vale $\ln 2 \approx 0{,}693$, la pérdida de adivinar con una moneda al aire; es lo que muestran las curvas de la @fig-m3-curvas-aprendizaje-configuraciones.

### Métricas {#sec-m3-metricas}

Para cada usuario evaluado $u$, sea $L_u(K)$ su lista de los $K$ primeros destinos (sin los que ya tiene en lo aprendido) y $\mathcal R_u$ sus destinos relevantes, aquí el destino escondido, así que $|\mathcal R_u| = 1$. Con $\mathrm{rel}_r = 1$ si el destino en la posición $r$ es relevante:

$$\text{Precision@}K = \frac{|L_u(K) \cap \mathcal R_u|}{K}, \qquad \text{Recall@}K = \frac{|L_u(K) \cap \mathcal R_u|}{|\mathcal R_u|}, \qquad \text{NDCG@}K = \frac{\sum_{r=1}^{K} \mathrm{rel}_r / \log_2(r + 1)}{\text{IDCG@}K}.$$

El NDCG se define como en @jarvelin2002. Cada métrica se promedia sobre los usuarios. Con un solo relevante, $\text{IDCG@}K = 1$, Recall@K coincide con HitRate@K, Precision@K = Recall@K / K, y NDCG@K vale $1/\log_2(r+1)$ si el destino escondido quedó en la posición $r \le K$ y 0 si no. La cobertura mide qué parte del catálogo llega a recomendarse:

$$\text{Cobertura@}K = \frac{\bigl|\bigcup_{u} L_u(K)\bigr|}{|\mathcal I|}.$$

Las métricas por lugar aplican la misma idea a los 5 lugares: el puntaje de un lugar es el máximo de los puntajes de sus IDs, y HitRate@K por lugar vale 1 si el lugar del destino escondido está entre los $K$ primeros lugares.
