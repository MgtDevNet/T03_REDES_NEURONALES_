# Reporte técnico (entrada de blog)

El reporte se escribe en Markdown, una sección por archivo, y se convierte en **una sola página
HTML autocontenida** (`blog/index.html`, con figuras y fórmulas incluidas) con un solo comando:

```bash
python reporte/construir.py                      # verifica las reglas y genera el blog
python reporte/construir.py --verificar-enlaces  # además consulta cada DOI en Crossref y cada URL
```

La primera vez: `python -m pip install -r requirements.txt` (incluye `pypandoc_binary`, que trae Pandoc).

## Dónde va cada cosa

| Archivo | Contenido | Responsable |
|---|---|---|
| `secciones/00_presentacion.md` | Título, autores, resumen y enlaces (repositorio, app, videos) | Equipo |
| `secciones/01_introduccion.md` | Problema de la empresa y regla de comparación justa | Equipo |
| `secciones/02_fundamentacion_comun.md` | Neurona, activaciones, retropropagación, optimizador, regularización | Equipo |
| `secciones/10_modulo1.md` | Módulo 1: demanda y flota | Módulo 1 |
| `secciones/20_modulo2.md` | Módulo 2: conducción distractiva | Módulo 2 |
| `secciones/30_modulo3.md` | Módulo 3: recomendación | Módulo 3 |
| `secciones/40_discusion.md` | Discusión general | Equipo |
| `secciones/50_etica.md`, `60_uso_ia.md`, `70_caceria.md` | Secciones comunes (cada módulo agrega su subsección) | Equipo |
| `secciones/99_referencias.md` | Lista de referencias (se genera sola; no editar) | — |
| `referencias.yaml` | Todas las referencias, una vez cada una | Quien cite |
| `figuras/` | Figuras del reporte (también se pueden enlazar las de cada módulo) | Cada módulo |
| `estilos/` | APA 7 en español (`apa-es.csl`) y apariencia (`blog.css`) | — |

Los archivos se unen en orden alfabético. La numeración de secciones la pone Pandoc: los títulos
van **sin número** (`## Datos`, no `## 1. Datos`).

## Reglas (el script las verifica y no genera el blog si alguna falla)

El enunciado exige APA 7, que todas las referencias existan y sean verificables, y que toda
figura y tabla esté numerada, tenga título y fuente, y se cite en el texto.

### Figuras

```markdown
Como muestra la @fig-m1-cobertura, el registro de 2024 está casi vacío.

![Cobertura mensual de registros](figuras/m1_cobertura.png){#fig-m1-cobertura}

Nota. Elaboración propia con datos de la Superintendencia de Transporte [-@supertransporte2026].
```

* Etiqueta `{#fig-...}` única; usen el prefijo del módulo (`fig-m1-`, `fig-m2-`, `fig-m3-`).
* El texto entre corchetes es el **título** (APA: va en cursiva encima de la figura).
* El párrafo `Nota.` es obligatorio y lleva la **fuente**.
* En el texto se menciona con `@fig-...` → «Figura 3» con enlace. **No escriban el número a mano**:
  se renumera solo al agregar o mover figuras.
* La ruta puede ser `figuras/...` o una figura de un módulo (`modulo3_recomendacion/figures/...`),
  así no se duplican y siguen siendo regenerables desde el código.

### Tablas

```markdown
La @tbl-m1-referencia resume el desempeño de los modelos de referencia.

Tabla: Desempeño de los modelos de referencia {#tbl-m1-referencia}

| Modelo | MAE |
|---|---:|
| Ingenuo | 65.98 |

Nota. Elaboración propia (`results/metricas_referencia.csv`).
```

### Citas

| En el texto | Resultado |
|---|---|
| `[@hyndman2006]` | (Hyndman y Koehler, 2006) |
| `@hyndman2006` | Hyndman y Koehler (2006) |
| `[@cst1951; @ley2101_2021]` | (Código Sustantivo del Trabajo…, 1951; Congreso…, 2021) |
| `[-@supertransporte2026]` | (2026) — cuando el autor ya se nombró en la frase |
| `[@cho2014, p. 1725]` | (Cho et al., 2014, p. 1725) |

La lista de referencias se arma sola con **solo** lo citado, en orden alfabético y con sangría francesa.

### Agregar una referencia a `referencias.yaml`

1. **Verificarla en la fuente primaria** (no copiarla de una respuesta de IA ni de otro trabajo):
   Crossref o la página de la revista para artículos, arXiv, el Diario Oficial o un normograma
   oficial para normas, la página del conjunto de datos para datos.
2. Si tiene DOI, la entrada sale casi lista desde el propio DOI:
   `curl -LH "Accept: application/vnd.citationstyles.csl+json" https://doi.org/10.xxxx/yyyy`
3. Copiar el formato de una entrada parecida del archivo (artículo, congreso, libro, conjunto de
   datos o norma) y anotar en `verificado:` dónde y cuándo se comprobó.
4. Correr `python reporte/construir.py --verificar-enlaces`: compara título y año con Crossref
   y prueba cada URL.

### Otras convenciones

* Fórmulas en LaTeX: `$...$` en línea y `$$...$$` en bloque.
* Lo que falta se marca con `> **Pendiente (quién):** ...` para que se vea en el borrador.
* Los diagramas Mermaid no se ven en el blog: deben ser una figura (PNG) generada desde el código.

## Publicación en GitHub Pages

El blog se publica solo en **https://mgtdevnet.github.io/T03_REDES_NEURONALES_/** con el workflow `.github/workflows/reporte.yml`:

* **Push a `main`** que toque `reporte/` o alguna carpeta `modulo*/figures/`: GitHub corre `python reporte/construir.py` y, si pasa, publica `reporte/blog/index.html`.
* **Pull request a `main`**: solo construye y verifica. Si hay una figura huérfana o una cita que no existe, el PR queda en rojo y no se publica nada.
* **A mano**: pestaña *Actions* → *Reporte (blog)* → *Run workflow*.

El HTML no se sube al repositorio (`reporte/blog/` está en `.gitignore`): siempre se genera desde los Markdown. Si el workflow falla, se ve el mismo mensaje que al correr `python reporte/construir.py` en local.
