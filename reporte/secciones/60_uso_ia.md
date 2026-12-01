# Uso de inteligencia artificial

> **Pendiente (equipo):** el enunciado pide **los principales prompts utilizados** y una discusión de su impacto en el resultado final, para los tres módulos.

## Módulo 1

Se usaron asistentes de IA generativa como apoyo para: (i) la estructura inicial de los scripts de limpieza, del modelado en PyTorch y de las pruebas unitarias; (ii) el diagnóstico de cuellos de botella de cómputo en CPU y GPU; y (iii) la redacción y el formato de reportes y visualizaciones. Todas las métricas, los resultados de entrenamiento (30 semillas en GPU), los cálculos de flota y conductores y las citas normativas se ejecutaron y se contrastaron con fuentes primarias, y se verificaron con 23 pruebas automáticas (`modulo1_demanda/tests/`). Los errores detectados en respuestas de la IA se documentan en la sección de cacería de la alucinación.

## Módulo 2

> **Pendiente (módulo 2):** principales prompts utilizados y discusión de su impacto en el resultado final.

## Módulo 3 {#sec-m3-uso-ia}

En el módulo 3 usamos Claude (en Claude Code) como asistente durante todo el desarrollo: para estudiar la teoría, escribir los scripts, correr los análisis y redactar borradores del informe. Las decisiones las tomamos nosotros, y cada cifra quedó en un script versionado que se puede volver a correr. La @tbl-m3-prompts-principales-modulo resume los prompts que más influyeron en el resultado.

Tabla: Prompts principales del módulo 3 y su impacto {#tbl-m3-prompts-principales-modulo}

| Prompt (literal) | Impacto en el resultado |
|----|----|
| «Quiero que empezemos paso a paso, además, cabe recalcar que apenas estoy aprendiendo por lo que quiero que seas muy explícito con cada decisión y cosa que hagas…» | Fijó la forma de trabajo: un paso a la vez, cada decisión explicada y registrada en `DECISIONES.md`, y una carpeta de teoría para estudiar. |
| «como se sabe que las notas se reparten casi por igual entre 1 y 5?, donde se vió su correlación con popularity? hiciste un análisis descriptivo y no me mostraste?» | Destapó que la IA daba cifras sin mostrar de dónde salían. Desde ahí, todo análisis queda en un script con sus tablas de evidencia (hallazgos 1 y 2, @sec-m3-caceria). |
| «recomiendas ese plan? con respecto a lo que se quiere hacer» | Llevó a probar cada modelo con datos simulados de respuesta conocida antes de usarlo, y a fijar el criterio de selección antes de ver los resultados. |
| «puedes verificar los datos del informe que llevamos hasta el momento? que no este nada mal o malas interpretaciones, etc» | Generó `src/verificar_informe.py`, que comprueba 37 cifras del informe, y encontró errores de interpretación de la IA (hallazgos 6 y 7, @sec-m3-caceria). |
| «puedes revisar nuevamente las instrucciones del trabajo para el módulo 3 y revisar que no falte nada?» | Encontró requisitos que faltaban: un solo comando, archivo de configuración, demo, mínimo y máximo de las semillas, pérdida de validación y discusión. |

Nota. Elaboración propia a partir de la conversación de desarrollo del módulo 3 (23 al 26-nov-2026).

**Impacto.** La IA aceleró mucho el trabajo: escribió el código, las pruebas y los borradores, y propuso verificaciones útiles, como las pruebas con datos simulados y las pruebas estadísticas contra el azar. Pero también se equivocó con seguridad: conclusiones prematuras, cifras incompletas, interpretaciones exageradas y una referencia imprecisa. Los 9 hallazgos de la @sec-m3-caceria se detectaron porque exigimos evidencia para cada afirmación, revisamos el informe completo con un script y verificamos las referencias en fuentes primarias. La lección es que la IA es útil para producir, pero lo que produce hay que comprobarlo.
