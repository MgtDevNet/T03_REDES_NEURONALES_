# Ética

> **Pendiente (equipo):** completar con los módulos 2 (privacidad de los conductores en las imágenes, sesgos del conjunto de Bangladesh) y 3 (datos de usuarios, licencia del conjunto) y con los riesgos de cada sistema si se implementara.

## Módulo 1

* **Privacidad y datos agregados:** el estudio usa exclusivamente registros administrativos abiertos y agregados por ruta y fecha, sin datos personales ni identificadores de pasajeros o conductores, de acuerdo con el régimen colombiano de protección de datos personales [@ley1581_2012].
* **Bienestar laboral y seguridad vial:** dimensionar los conductores con margen normativo [@cst1951; @ley2101_2021; @ley2466_2025] y pausas contra la fatiga [@res40595_2022] protege a pasajeros y trabajadores frente a jornadas extenuantes en temporada alta.
* **Equidad territorial:** un modelo global entrenado sobre las 853 rutas, incluidos municipios intermedios y rurales, evita que las rutas de menor volumen queden sin modelo; aun así, conviene vigilar el error relativo en las rutas pequeñas, donde la variación porcentual es mayor.

## Módulo 2

> **Pendiente (módulo 2):** manejo de las imágenes (licencia CC BY 4.0 del conjunto, uso académico), privacidad de los conductores si se implementara (las cámaras graban rostros; qué se guarda, quién lo ve y por cuánto tiempo, consentimiento), sesgos del conjunto (conductores de Bangladesh, cámaras de celular, pocas mujeres o pocas condiciones nocturnas si es el caso) y riesgos del sistema (falsas alarmas que llevan a ignorarlo, uso de los eventos para sancionar sin revisión humana, desempeño peor en conductores o cabinas poco representados).

## Módulo 3 {#sec-m3-etica}

- **Manejo de datos.** El conjunto es público [@mehra2024]. Su licencia es contradictoria: los metadatos dicen MIT, la descripción dice CC0 y, a la vez, «free to use for non-commercial purposes». Lo usamos solo con fines académicos. Los nombres y correos de los usuarios, que son ficticios, se eliminan en el preprocesamiento.
- **Privacidad de los usuarios.** La app no tiene registro ni base de datos: un usuario existente se elige de una lista y un perfil nuevo vive solo durante la sesión, sin guardarse. En un sistema real, el historial de viajes y la composición del grupo (por ejemplo, si viajan niños) son datos personales: habría que pedir consentimiento informado, explicar para qué se usan y guardar solo lo necesario.
- **Sesgos del conjunto.** Los datos son sintéticos: cualquier patrón que aprenda un modelo es un artefacto del generador y no dice nada de viajeros reales. Además el catálogo tiene solo 5 lugares de India, solo 3 combinaciones de preferencias y el género es binario. El caso de «City, Historical», a quien la red le recomienda primero Kerala porque así está en los datos (@sec-m3-ejemplos), muestra que el modelo reproduce lo que hay en los datos aunque contradiga lo que el usuario dice preferir.
- **Riesgos si se implementara.** (1) *Concentración de la demanda:* seguir la popularidad enviaría a casi todos a Jaipur (5 veces la capacidad actual) y la red a Kerala (1,7 veces), con rutas saturadas y peor servicio (@sec-m3-amontonan). (2) *Recomendaciones poco útiles:* con aciertos casi iguales al azar, el cliente aprendería a ignorarlas, justo el riesgo que plantea el enunciado. (3) *Burbuja:* la red recomienda lo mismo a todos los de un perfil. (4) *Extrapolación:* con combinaciones de preferencias que no están en los datos, el resultado puede no tener sentido (Beach + Nature deja a Goa de último). (5) *Campañas mal evaluadas:* la estimación de la @sec-m3-campana mide propensión, no el efecto del anuncio.
- **Mitigaciones propuestas.** Límites de clientes por ruta y diversidad en las listas; avisar en la app cuando un perfil es una combinación nueva; medir el efecto real de las recomendaciones y las campañas con pruebas A/B antes de confiar en ellas; y reentrenar y auditar el modelo con datos reales.
