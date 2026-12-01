# Uso de inteligencia artificial

## Módulo 1

Se usaron asistentes de IA generativa como apoyo para: (i) la estructura inicial de los scripts de limpieza, del modelado en PyTorch y de las pruebas unitarias; (ii) el diagnóstico de cuellos de botella de cómputo en CPU y GPU; y (iii) la redacción y el formato de reportes y visualizaciones. Todas las métricas, los resultados de entrenamiento (30 semillas en GPU), los cálculos de flota y conductores y las citas normativas se ejecutaron y se contrastaron con fuentes primarias, y se verificaron con 23 pruebas automáticas (`modulo1_demanda/tests/`). Los errores detectados en respuestas de la IA se documentan en la sección de cacería de la alucinación.

## Módulo 2 {#sec-m2-uso-ia}

### Prompt 1

> Hola claude, tengo el nuevo trabajo de mi materia de redes neuronales y algoritmos bioinspirados. Voy a pasarte el pdf y quiero que hagamos énfasis en el objetivo de cada módulo, qué debo de tener en cuenta para un desarrollo teórico y practico perfecto. No desgloses mucho, quiero ideas generales, precisas, intuitivas. Aparte dime cuáles serían los errores comunes y qué debo de evitar hacer en cada uno para que mi trabajo sea impecable

### Respuesta 1 (fragmento del módulo 2)

> **Módulo 2: Conducción distractiva**
>
> **Objetivo:** convertir una imagen en una alerta útil. Aquí lo importante es el umbral: una alarma falsa frecuente hace que los conductores ignoren el sistema, y una distracción no detectada es riesgo real.
>
> **Para hacerlo bien:**
>
> * Parte del hecho de que el dataset ya trae aumento de datos, así que hay mucha casi-duplicación.
> * La partición debe ser sin fuga, y debes demostrarla (hashing perceptual, agrupación de imágenes similares).
> * El baseline es regresión logística sobre características de una red congelada.
> * Compara una CNN desde cero con transfer learning, y usa Grad-CAM para ver si el modelo mira al conductor o al fondo.
>
> **Errores a evitar:**
>
> * Aumentar o dividir mal, dejando versiones de la misma foto en entrenamiento y prueba. Es el error más grave y deja resultados falsamente excelentes.
> * Reportar solo exactitud en lugar de F1 macro, precisión y sensibilidad por clase.
> * Elegir el umbral con el conjunto de prueba (hazlo en validación).
> * Olvidar la normalización que exige la red preentrenada.
> * Mostrar Grad-CAM sin interpretarlo, o ignorar que los datos son de Bangladesh y no de Colombia.

### Prompt 2

> Claude, a mi me toco el punto 2, quisiera que me lo expliques de forma muy intuitiva, con ejemplos si es posible. Quiero que sepas que nunca he trabajado con imagenes, así que es algo nuevo para mi

### Respuesta 2 (fragmento)

> **Trampas típicas de principiante**
>
> * Olvidar normalizar como lo hizo la red preentrenada.
> * Evaluar sin poner el modelo en modo evaluación (`model.eval()` en PyTorch), lo que deja el dropout y la batch norm activos.
> * Aplicar aumento de datos a validación o prueba.
> * Entrenar muchas épocas sin parada temprana y sobreajustar.
> * Mostrar Grad-CAM de aciertos únicamente (hay que mostrar también los errores).

### Impacto de los prompts en el resultado

El primer prompt orientó el planteamiento del módulo 2. La respuesta resumió su objetivo (convertir una imagen en una alerta útil, equilibrando las falsas alarmas y las distracciones no detectadas) y entregó una lista de verificación de los riesgos principales: fuga de información por el aumento de datos previo, métricas por clase en lugar de solo exactitud, elección del umbral en validación, normalización exigida por la red preentrenada e interpretación de Grad-CAM sobre aciertos y errores. Su impacto fue de organización y priorización: indicó qué verificar primero y con qué criterio.

El segundo prompt cumplió una función formativa. Al no haber experiencia previa trabajando con imágenes, la explicación intuitiva (los filtros convolucionales como una lupa que recorre la imagen, *softmax* y entropía cruzada, red congelada frente a ajuste fino, y la fuga de información por duplicados) facilitó aprender los conceptos del módulo y preparar la fundamentación matemática que exige el enunciado. Su impacto recae sobre la comprensión.

## Módulo 3 {#sec-m3-uso-ia}

En el módulo 3 usamos Claude (en Claude Code) como asistente durante todo el desarrollo: para estudiar la teoría, escribir los scripts, correr los análisis y redactar borradores del informe. Las decisiones las tomamos nosotros, y cada cifra quedó en un script versionado que se puede volver a correr. La @tbl-m3-prompts-principales-modulo resume los prompts que más influyeron en el resultado.

Tabla: Prompts principales del módulo 3 y su impacto {#tbl-m3-prompts-principales-modulo}

| Prompt (literal) | Impacto en el resultado |
|----|----|
| «Quiero que empezemos paso a paso, además, cabe recalcar que apenas estoy aprendiendo por lo que quiero que seas muy explícito con cada decisión y cosa que hagas…» | Fijó la forma de trabajo: un paso a la vez, cada decisión explicada y registrada en `DECISIONES.md`, y una carpeta de teoría para estudiar. |
| «como se sabe que las notas se reparten casi por igual entre 1 y 5?, donde se vió su correlación con popularity? hiciste un análisis descriptivo y no me mostraste?» | Destapó que la IA daba cifras sin mostrar de dónde salían. Desde ahí, todo análisis queda en un script con sus tablas de evidencia (hallazgos 1 y 2, @sec-m3-caceria). |
| «recomiendas ese plan? con respecto a lo que se quiere hacer» | Llevó a probar cada modelo con datos simulados de respuesta conocida antes de usarlo, y a fijar el criterio de selección antes de ver los resultados. |
| «puedes verificar los datos del informe que llevamos hasta el momento? que no este nada mal o malas interpretaciones, etc» | Generó `src/verificar_informe.py`, que comprueba 37 cifras del informe, y encontró errores de interpretación de la IA. |
| «puedes revisar nuevamente las instrucciones del trabajo para el módulo 3 y revisar que no falte nada?» | Encontró requisitos que faltaban: un solo comando, archivo de configuración, demo, mínimo y máximo de las semillas, pérdida de validación y discusión. |

Nota. Elaboración propia a partir de la conversación de desarrollo del módulo 3 (23 al 26-nov-2026).

**Impacto.** La IA aceleró mucho el trabajo: escribió el código, las pruebas y los borradores, y propuso verificaciones útiles, como las pruebas con datos simulados y las pruebas estadísticas contra el azar. Pero también se equivocó con seguridad: conclusiones prematuras, cifras incompletas, interpretaciones exageradas y una referencia imprecisa. Los 5 hallazgos de la @sec-m3-caceria se detectaron porque exigimos evidencia para cada afirmación, revisamos el informe completo con un script y verificamos las referencias en fuentes primarias. La lección es que la IA es útil para producir, pero lo que produce hay que comprobarlo.
