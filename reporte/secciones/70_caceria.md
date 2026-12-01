# Cacería de la alucinación {#sec-caceria}

> **Pendiente (equipo):** mínimo cinco hallazgos, al menos uno por módulo, que cubran al menos tres categorías (matemáticas, código, datos del mundo real, bibliografía, conceptos). Cada uno con: prompt literal, respuesta de la IA, cómo se sospechó, evidencia, corrección y lección aprendida. El módulo 1 aporta dos (datos del mundo real y código), el módulo 2, tres (código y datos) y el módulo 3, nueve.

## Módulo 1 {#sec-m1-caceria}

### Hallazgo 1. Norma equivocada sobre la jornada de los conductores (datos del mundo real)

1. **Prompt literal:** *«Genera un archivo `configs/operacion.yaml` con los parámetros operativos estándar de transporte intermunicipal en Colombia (capacidades de bus, ocupación, tiempos de ciclo y normativa vigente de jornada laboral máxima de conductores para calcular cuántos conductores requiere cada vehículo).»*
2. **Respuesta de la IA:** generó el bloque `conductores` con `jornada_max_horas_dia: 8.0` y anotó como respaldo legal: `# Resolución 1223 de 2014 (MinTransporte): límite máximo de 8 horas diarias de conducción para conductores de transporte intermunicipal de pasajeros`.
3. **Cómo se sospechó:** al revisar la trazabilidad legal para la pregunta de negocio sobre conductores, resultó incoherente que una resolución ministerial regulara la jornada laboral ordinaria, que es materia del Código Sustantivo del Trabajo.
4. **Evidencia:** el texto oficial de la Resolución 1223 de 2014 [@res1223_2014] restringe su objeto a los requisitos del *curso básico obligatorio de capacitación para los conductores de vehículos de carga que transportan mercancías peligrosas*; no regula la jornada de los conductores de pasajeros.
5. **Corrección:** se eliminó esa referencia de `configs/operacion.yaml` y de la documentación, y se sustituyó por las fuentes primarias vigentes: artículo 161 del Código Sustantivo del Trabajo [@cst1951], modificado por la Ley 2101 de 2021 [@ley2101_2021] y por el artículo 11 de la Ley 2466 de 2025 [@ley2466_2025]; la gestión de la fatiga quedó en un bloque aparte, según la metodología de los Planes Estratégicos de Seguridad Vial [@res40595_2022].
6. **Lección:** los modelos de lenguaje mezclan números de normas reales del mismo ministerio con ámbitos de aplicación distintos. Toda cita legal debe contrastarse con el texto oficial antes de usarla como parámetro de negocio.

### Hallazgo 2. Festivo duplicado el 30 de junio de 2025 (código)

1. **Prompt literal:** *«Implementa en Python el calendario oficial de festivos de Colombia (2021–2027) según la Ley 51 de 1983 (Ley Emiliani) para generar `festivos.csv` y las banderas de calendario usadas en el EDA y en los modelos.»*
2. **Respuesta de la IA:** implementó `festivos_colombia_anio(anio)` en `src/calendario.py` concatenando cada festivo trasladable sin verificar colisiones de fecha, y generó por separado un diccionario manual `FESTIVOS_COLOMBIA[2025]` en `src/eda_utils.py` con 17 fechas.
3. **Cómo se sospechó:** en la auditoría de llaves primarias de `data/processed/festivos.csv`, el número de filas (126) no coincidió con el de fechas únicas (125), y al unir por fecha en los cuadernos apareció una duplicación el `2025-06-30`.
4. **Evidencia:** en 2025 la Pascua cayó el 20 de abril; el Sagrado Corazón (Pascua + 68 días, trasladado al lunes siguiente según la Ley 51 de 1983 [@ley51_1983]) cayó el **lunes 30 de junio de 2025**, el mismo lunes al que se trasladó San Pedro y San Pablo (29 de junio). `calendario.py` emitía dos filas para esa fecha, mientras `eda_utils.py` omitía San Pedro y San Pablo.
5. **Corrección:** en `src/calendario.py` se consolidaron los festivos por fecha única, con 0 duplicados (125 filas únicas en `festivos.csv`), y se sincronizó `FESTIVOS_COLOMBIA[2025]` en `src/eda_utils.py`.
6. **Lección:** las reglas de calendario que dependen de la Pascua producen colisiones reales entre festivos móviles y festivos fijos trasladables; todo generador de tablas de dimensiones debe tener pruebas automáticas de unicidad de la clave primaria.

## Módulo 2 {#sec-m2-caceria}

### Hallazgo 1. Agrupación excesiva con pHash (código y datos)

1. **Fragmento del prompt:** *«Primero tenemos que tener en cuenta el readme que hay ahi».*
2. **Respuesta de la IA:** la primera implementación aceptaba pares con distancia de Hamming de hasta diez bits en el pHash y agrupaba coincidencias transitivas.
3. **Cómo se sospechó:** el interior del vehículo podía dominar el hash aunque cambiaran el conductor o la actividad.
4. **Evidencia:** se hallaron 642.710 pares candidatos, 439.646 con etiquetas distintas. Un solo grupo reunió 6.624 de 7.276 imágenes y la división exploratoria quedó en 429 imágenes de entrenamiento, 68 de validación y 6.779 de prueba.
5. **Corrección:** se añadió un requisito de correlación de píxeles alineados y se verificaron nuevamente los pares entre particiones (@sec-m2-particion).
6. **Lección:** al agrupar por componentes conexas, es necesario inspeccionar los tamaños de los grupos y el reparto entre conjuntos. Una cadena de coincidencias débiles puede unir muchas imágenes distintas.

### Hallazgo 2. Una dependencia que no estaba en el proyecto (código)

1. **Prompt literal:** *«Listo, vuelve a pasarme los códigos para ir desarrollando paso a paso y obtener los resultados para mi trabajo».*
2. **Respuesta de la IA:** el script de entrenamiento de las redes guardaba la tabla de la búsqueda de hiperparámetros con la función `study.trials_dataframe()` de Optuna y su método `to_csv`.
3. **Cómo se sospechó:** la IA había asegurado que el código estaba probado, pero esa función depende de la librería `pandas`, que no figura en el `requirements.txt` del equipo.
4. **Evidencia:** al correr el modo de demostración en un entorno instalado solo con `requirements.txt`, las dos primeras configuraciones de la búsqueda terminaron y el programa se detuvo con `ImportError: Tried to import 'pandas' but failed [...] No module named 'pandas'`. El entorno de pruebas de la IA sí tenía `pandas` instalado, por eso el error no apareció allí.
5. **Corrección:** la tabla se escribe con el módulo `csv` de la biblioteca estándar de Python, sin agregar dependencias. Se verificó repitiendo la demostración en un entorno sin `pandas` (commit `5184545`).
6. **Lección:** un código «probado» solo lo está en el entorno donde se probó. Hay que verificarlo en un entorno limpio, creado únicamente con las dependencias declaradas; el modo de demostración de menos de dos minutos cumplió justamente esa función.

### Hallazgo 3. Configuraciones fallidas contadas como hechas (código)

1. **Prompt literal:** *«Lo que quiero que hagas es una descripción muy clara del paso a paso para que mi compañera entrene la otra red».*
2. **Respuesta de la IA:** para que la búsqueda pudiera reanudarse si Colab se desconectaba, el código calculaba las configuraciones pendientes como `trials - len(study.trials)`, es decir, el total pedido menos todas las configuraciones registradas.
3. **Cómo se sospechó:** Optuna registra también las configuraciones que fallan (por ejemplo, por falta de memoria en la GPU o por un error de red), con el estado `FAIL`. Contarlas como hechas reduce en silencio el número de configuraciones realmente evaluadas.
4. **Evidencia:** al simular el cuaderno de Colab antes del entrenamiento real, una configuración falló por un error de descarga y quedó registrada en el estudio; al repetir la celda, el código la habría considerado parte del presupuesto y la búsqueda habría terminado con menos configuraciones de las pedidas. Si todas hubieran fallado, el programa se habría detenido con un error poco claro al buscar la mejor configuración.
5. **Corrección:** solo cuentan las configuraciones con estado `COMPLETE` o `PRUNED`; las fallidas se vuelven a intentar y, si ninguna termina bien, el programa muestra un mensaje explicativo (commit `d448013`).
6. **Lección:** en procesos que se reanudan, hay que contar lo que realmente terminó bien, no lo que quedó registrado. Los estados de error deben revisarse de forma explícita.

## Módulo 3 {#sec-m3-caceria}

El enunciado pide documentar hallazgos en los que **una herramienta de IA** generó algo incorrecto, impreciso, desactualizado o subóptimo durante el trabajo. Para cada hallazgo se reportan el prompt literal, la respuesta, cómo se sospechó, la evidencia, la corrección y la lección aprendida. La @tbl-m3-resumen-hallazgos-modulo resume los hallazgos del módulo 3, todos de la IA usada en el desarrollo (Claude, en Claude Code).

Tabla: Resumen de los hallazgos del módulo 3 {#tbl-m3-resumen-hallazgos-modulo}

| \# | Hallazgo | Categoría del enunciado | Gravedad |
|----|----|----|----|
| 1 | «Las preferencias no tienen relación con las visitas», y luego «la relación es significativa» | Datos del mundo real (características del conjunto) | Alta |
| 2 | Correlación nota–popularidad reportada de forma incompleta | Datos del mundo real | Baja |
| 3 | Propuesta de un «hallazgo» que no cumple la definición del enunciado | Ninguna de las categorías (interpretación del enunciado) | Media |
| 4 | Propuso «escoger el dataset» cuando el enunciado ya lo fija | Datos del mundo real | Baja |
| 5 | Hipótesis enunciadas con dirección («más») contrastadas con pruebas sin dirección | Matemáticas (estadística) | Media |
| 6 | Afirmaciones del informe que no coincidían con sus propias tablas | Datos del mundo real (resultados del trabajo) | Media |
| 7 | «Confirmar con 30 semillas» como si bastara para comparar modelos | Conceptos (estadística) | Alta |
| 8 | La cobertura de la factorización interpretada como una virtud («reparte más») | Conceptos (interpretación de un resultado) | Media |
| 9 | Referencia con año y conferencia imprecisos (Probabilistic Matrix Factorization) | Bibliografía | Baja |

Nota. Elaboración propia a partir de la conversación de desarrollo del 23 al 26-nov-2026.

### Hallazgo 1. Conclusión estadística prematura sobre preferencias y visitas

Prompt (literal)

:   > Quiero que empezemos paso a paso, además, cabe recalcar que apenas estoy aprendiendo por lo que quiero que seas muy explícito con cada decisión y cosa que hagas pues nunca he trabajado en un sistema de recomendación, podemos subir a esa misma carpeta de modulo3_recomendacion una parte de teoría para yo ir allí y leer todo lo referente a al fundamentación matemática, que se usa para un sistema de recomendación, como hacerlo y que se relacione con este trabajo. descargué el zip con los datos y está en modulo3_recomendacion/data/raw

Respuesta de la IA

:   > **Las visitas no tienen relación con las preferencias.** Solo el 41,7 % de las visitas coincide con lo que el usuario dice que le gusta, y por puro azar se esperaría un 40 %.

    Más adelante, al rehacer el cálculo, la IA pasó al extremo opuesto y escribió que había «una relación débil pero real» y «estadísticamente significativa» (p-valor = 0,019).

Cómo se sospechó
:   Preguntamos de dónde salían las cifras («¿hiciste un análisis descriptivo y no me mostraste?»). La primera conclusión no tenía ninguna prueba estadística y no estaba guardada en ningún script. Al escribir el script reproducible apareció otro resultado.

Evidencia
:   \(a\) La cifra del 41,7 % salía solo del historial; con la unión de tablas, que es la que usa el modelo, la coincidencia es del 42,3 %, con p-valor = 0,019 en las pruebas binomial, de permutación y chi-cuadrado (`results/inventario/tabla_06.csv`). (b) Dentro del conjunto de seis hipótesis de la tarea 2, la corrección de Bonferroni lleva ese p a 0,11 (`results/descriptivo/tabla_04.csv`) [@bland1995]. Ninguna de las dos afirmaciones de la IA era correcta tal como se dijo.

Corrección
:   «Hay una diferencia pequeña (42,3 % frente a 40 %) que no resiste la corrección por pruebas múltiples.» Se corrigieron `DECISIONES.md` y el borrador, y la corrección quedó señalada con ⚠️.

Lección
:   Toda afirmación sobre los datos debe salir de un script versionado que se pueda revisar, usar el mismo subconjunto de datos que usará el modelo y corregirse por pruebas múltiples cuando se contrastan varias hipótesis.

### Hallazgo 2. Cifra de correlación incompleta

Prompt (literal)

:   > por último, es importante que vayas teniendo en cuenta ideas para escribir todo lo que se necesite para este módulo 3 del informe por tanto. Una pregunta ¿Cómo sabes que son sintéticos los datos?

Respuesta de la IA

:   > La popularidad del destino no tiene relación con la calificación: la correlación es 0,03.

Cómo se sospechó
:   Preguntamos «¿dónde se vio su correlación con popularity?». Al pedir la tabla completa aparecieron dos correlaciones, no una.

Evidencia
:   `results/inventario/tabla_05.csv`: Pearson 0,044 en reseñas (p-valor = 0,17) y 0,026 en historial (p-valor = 0,41). La IA solo había reportado la del historial, sin p-valor ni tamaño de muestra, y esa cifra pasó a nuestra redacción de las decisiones.

Corrección
:   «Correlación de 0,03 a 0,04, no significativa en ninguna de las dos tablas.» La conclusión no cambia, pero la cifra quedó completa.

Lección
:   Pedir siempre la tabla completa (todas las fuentes, con p y n) antes de copiar una cifra resumida al informe.

### Hallazgo 3. Un «hallazgo» que no cumplía la definición del enunciado

Prompt (literal)

:   > por último, es importante que vayas teniendo en cuenta ideas para escribir todo lo que se necesite para este módulo 3 del informe por tanto. Una pregunta ¿Cómo sabes que son sintéticos los datos?

Respuesta de la IA

:   En el archivo de ideas del informe escribió:

    > **Candidato fuerte:** el título y la descripción del dataset («India Travel Recommender System», reseñas «generadas por usuarios», un historial de viajes) sugieren datos de comportamiento real con una señal aprovechable, pero el análisis muestra 5 destinos clonados \[…\]

Cómo se sospechó
:   Al preparar este borrador se leyó la sección común del enunciado (pp. 9–10), que hasta entonces no se había consultado.

Evidencia
:   El enunciado pide documentar «hallazgos en los que **una IA** generó algo incorrecto, impreciso, desactualizado o subóptimo». Una descripción engañosa de un conjunto de datos en Kaggle no es un error de una IA.

Corrección
:   Se retiró como hallazgo. El hecho (la descripción de Kaggle no coincide con los datos) sigue en la sección «Datos» como evidencia de que el conjunto es sintético.

Lección
:   Leer la definición exacta de cada entregable en la fuente primaria (el enunciado) antes de aceptar una propuesta de la IA sobre cómo cumplirlo.

### Hallazgo 4. Propuso escoger un dataset que ya estaba fijado

Prompt (literal)

:   > Hola, recuerdas donde nos quedamos?

Respuesta de la IA

:   > Arrancar el **módulo 3 (recomendación)**: revisar el enunciado en `docs/instrucciones_trabajo_3.pdf`, escoger el dataset y montar el modelo de referencia.

Cómo se sospechó
:   La propia IA lo notó en el turno siguiente, al leer el README del módulo y el enunciado.

Evidencia
:   El enunciado (p. 5) dice «Usarán el conjunto *Travel Recommendation Dataset* \[…\] publicado en Kaggle por Aman Mehra», y el README del módulo, escrito en la sesión anterior, ya lo citaba.

Corrección
:   «El dataset no hay que escogerlo: el enunciado fija el *Travel Recommendation Dataset*.»

Lección
:   Antes de proponer próximos pasos, verificar qué está ya decidido en el repositorio y en el enunciado.

### Hallazgo 5. Hipótesis que no coincidían con la prueba usada

Prompt (literal)

:   > sigamos con el análisi descriptivo

Respuesta de la IA

:   Planteó seis hipótesis y las resumió en una tabla con la columna «¿Se sostiene?», sin escribir H₀ ni H₁:

    > H2. Con niños eligen más playa y naturaleza — no (de hecho, un poco menos)\
    > H5. Mayor `Popularity` atrae más interacciones — no (ρ = −0,01)

Cómo se sospechó
:   Al revisar el borrador pedimos mostrar de forma explícita la hipótesis nula, la alternativa y la prueba de cada fila («no se muestra explícitamente las hipótesis nula y alternativa ni que prueba se usa»). Al escribirlas, la hipótesis enunciada y lo que la prueba contrasta no coincidían.

Evidencia
:   \(a\) La hipótesis 2 afirma una dirección («**más** playa y naturaleza»), pero se contrastó con un chi-cuadrado de independencia con/sin niños × tipo (χ² = 6,13; gl = 4), que detecta cualquier diferencia en el reparto de los 5 tipos y no distingue si es «más» o «menos». (b) La hipótesis 5 afirma «mayor `Popularity` → **más** interacciones», pero la correlación de Spearman se calculó bilateral (H₁: ρ ≠ 0). (c) La tabla no mostraba H₀ ni H₁, así que el desajuste no se veía. Código: `src/descriptivo.py`, función `s4_hipotesis`; resultados en `results/descriptivo/tabla_04.csv`.

Corrección
:   La @tbl-m3-hipotesis-sobre-preferencias ahora escribe H₀ y H₁ tal como las contrasta cada prueba (por ejemplo, en la hipótesis 2: «el tipo visitado es independiente de viajar con niños» frente a «depende»), junto con el estadístico, el p-valor, el p-valor corregido y la decisión. Las conclusiones no cambian: en las seis no hay evidencia suficiente para rechazar H₀, y en la hipótesis 2 el dato va incluso en la dirección contraria (38,9 % con niños frente a 41,1 % sin niños).

Lección
:   Escribir H₀ y H₁ *antes* de elegir la prueba, y comprobar que la prueba contraste exactamente esa alternativa (con dirección o sin ella). Una tabla de «¿se sostiene?» sin hipótesis explícitas esconde este tipo de error.

### Hallazgo 6. Afirmaciones del informe que no coincidían con sus propias tablas

Prompt (literal)

:   > si

    (respuesta a «¿Escribo la sección del informe?», tras entrenar la red).

Respuesta de la IA

:   En la @sec-m3-resultados-red escribió:

    > La red es el único modelo que queda por encima del azar en las dos métricas por lugar, pero por poco

    y en la conclusión, que la red era «la única que puede recomendar a un perfil nuevo».

Cómo se sospechó
:   Antes de seguir con la tarea 6 pedimos verificar todo el informe («puedes verificar los datos del informe que llevamos hasta el momento? que no este nada mal o malas interpretaciones»). La IA escribió un script que recalcula las cifras y las compara con el texto (`src/verificar_informe.py`).

Evidencia
:   En la propia @tbl-m3-red-dos-torres, la factorización también queda por encima del azar en las dos métricas por lugar (60,4 % frente a 60 % y 20,4 % frente a 20 %). La popularidad y el azar también pueden recomendar a un perfil nuevo, aunque no de forma personalizada. La misma revisión encontró otros tres desajustes menores: un tiempo de cómputo (25 s escrito, 23 s en el archivo de resultados), una frase que decía que un texto aparecía «igual de seguido» en dos lugares con conteos de 63 y 80, y un p-valor de la @tbl-m3-predice-lugar-destino sin corregir aunque se habían probado 3 predictores.

Corrección
:   «La red es la que más se aleja del azar en las dos métricas por lugar, pero por poco», «la única que personaliza la recomendación para un perfil nuevo», 23 s, los conteos explícitos y el p-valor corregido (≈ 0,03).

Lección
:   Las frases que resumen una tabla («el único», «igual», «ninguno») son las que más fallan: hay que comprobarlas contra la tabla, idealmente con un script que se pueda volver a correr cuando el informe cambie.

### Hallazgo 7. «Confirmar con 30 semillas» como si bastara para comparar modelos

Prompt (literal)

:   > sigamos con el análisi descriptivo

Respuesta de la IA

:   En la conclusión de la tarea 2 escribió:

    > cualquier diferencia pequeña debe confirmarse con las 30 semillas antes de afirmarse

    y en la @sec-m3-implicaciones, «compararemos con 30 semillas antes de afirmar que un modelo es mejor que otro».

Cómo se sospechó
:   En la tarea 4, los intervalos entre semillas del azar (0,77–1,06) y de la popularidad (1,07–1,24) no se solapaban, lo que sugería que la popularidad ganaba; la prueba binomial decía lo contrario. Al verificar el informe, la frase de la tarea 2 resultó contradecir el recuadro de la @sec-m3-resultados-ref.

Evidencia
:   Las semillas solo miden la variación del entrenamiento y de los desempates, con los mismos 606 usuarios siempre. Con 606 usuarios, el error por muestreo de HitRate@10 es de unos 0,40 puntos, mayor que la diferencia entre popularidad y azar (0,25); la prueba binomial da p-valor = 0,41 (@tbl-m3-modelos-referencia-prueba). Confirmar «con 30 semillas» habría llevado a afirmar que la popularidad supera al azar.

Corrección
:   «…debe confirmarse con 30 semillas y con pruebas que tratan a los usuarios evaluados como muestra». Desde la tarea 4, toda comparación entre modelos lleva una prueba binomial o pareada por usuario.

Lección
:   La variación entre semillas y la variación por muestreo de usuarios son fuentes de incertidumbre distintas; para afirmar que un modelo es mejor hay que considerar las dos.

### Hallazgo 8. La cobertura de la factorización interpretada como una virtud

Prompt (literal)

:   > escribela pues a partir de ella es que lo revisaré, te preguntaré y si es necesario para que hagamos cambios

Respuesta de la IA

:   En la @sec-m3-resultados-ref escribió:

    > La popularidad recomienda a todos casi los mismos 16 destinos (1,6 % del catálogo), la factorización reparte más (17,4 %) y el azar cubre prácticamente todo.

Cómo se sospechó
:   Al responder la pregunta de negocio 2, la factorización mostró un patrón raro: solo el 1,2 % de sus recomendaciones iba al 10 % de destinos más populares, mucho menos que el azar (9,9 %). Un modelo que «reparte bien» no debería evitar lo popular.

Evidencia
:   Con λ = 1, cada aparición de un destino en el entrenamiento suma un castigo a su vector, así que los destinos más vistos terminan con los vectores más pequeños: norma media 0,060 en los 245 destinos sin interacciones y 0,009 en el que tiene 6. Por eso el 71 % del top-10 son destinos que el modelo nunca vio, que son solo el 24,5 % del catálogo (`src/diagnostico_factorizacion.py`).

Corrección
:   «La factorización cubre el 17,4 %, pero no porque reparta mejor: \[…\] el 71 % de su top-10 son destinos que nunca vio».

Lección
:   Antes de interpretar una métrica como buena, hay que mirar por qué el modelo produce ese número. Una cobertura alta puede venir de recomendar justo lo que el modelo menos conoce.

### Hallazgo 9. Referencia con año y conferencia imprecisos

Prompt (literal)

:   > Quiero que empezemos paso a paso, además, cabe recalcar que apenas estoy aprendiendo por lo que quiero que seas muy explícito con cada decisión y cosa que hagas pues nunca he trabajado en un sistema de recomendación, podemos subir a esa misma carpeta de modulo3_recomendacion una parte de teoría para yo ir allí y leer todo lo referente a al fundamentación matemática, que se usa para un sistema de recomendación, como hacerlo y que se relacione con este trabajo. descargué el zip con los datos y está en modulo3_recomendacion/data/raw

Respuesta de la IA

:   En las referencias de la teoría escribió:

    > Salakhutdinov, R., & Mnih, A. (2008). *Probabilistic Matrix Factorization.* NeurIPS.

Cómo se sospechó
:   Antes de entregar se verificó cada referencia en su fuente primaria. Varias venían sin volumen, páginas ni DOI.

Evidencia
:   El sitio oficial de los proceedings (proceedings.neurips.cc) incluye el artículo [@mnih2007] en *Advances in Neural Information Processing Systems 20*, es decir, la conferencia NIPS de 2007. El nombre «NeurIPS» se adoptó en 2018, y la página lista a los autores como «Andriy Mnih, Ruslan Salakhutdinov». Las demás referencias coincidieron con Crossref, arXiv y Kaggle; a la de Rendle et al. le faltaban las páginas (452–461).

Corrección
:   «Mnih, A., & Salakhutdinov, R. (2007). Probabilistic matrix factorization. En *Advances in Neural Information Processing Systems 20* (NIPS 2007).» Se completaron volumen, páginas y DOI de todas las referencias.

Lección
:   Las referencias que propone una IA pueden parecer correctas y tener detalles inventados o mezclados (año, nombre del congreso, orden de los autores). Hay que confirmarlas en una fuente primaria, como el DOI en Crossref o la página oficial del congreso.

### Verificaciones del módulo 3 que no encontraron error

El enunciado pide documentar también las verificaciones. Estas confirmaron lo que había dicho la IA:

- El «40 % esperado por azar» de la hipótesis 1: recalculado con la distribución real de tipos y con 5000 permutaciones, da 40,1 % (`results/inventario/tabla_06.csv`).
- La forma de Poisson como referencia del azar: el ajuste por destino da p-valor = 0,998 (`results/descriptivo/tabla_01.csv`).
- La partición: las verificaciones automáticas de `src/preprocesar.py` no encontraron fugas.

**Pendiente de verificar (categoría «Bibliografía»).** Las referencias del documento de teoría del módulo las propuso la IA y todavía no se han contrastado con su fuente primaria (DOI, volumen, páginas). Hay que hacerlo antes de entregar; si alguna falla, es un hallazgo nuevo.
