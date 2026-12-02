# TravesIA: redes neuronales para planear, cuidar y recomendar en el transporte

Trabajo 3 de *Redes Neuronales y Algoritmos Bio-Inspirados* (semestre 2026-2), Universidad Nacional de
Colombia, sede Medellín. Sistema para una empresa de transporte intermunicipal con tres módulos:

| Módulo | Problema | Red final | Carpeta |
|---|---|---|---|
| 1 | Pronóstico de demanda a 30 días y planeación de flota y conductores | GRU codificador–decodificador | [`modulo1_demanda/`](modulo1_demanda/) |
| 2 | Detección de conducción distractiva a partir de imágenes | MobileNetV3-Small con ajuste fino | [`modulo2_conduccion/`](modulo2_conduccion/) |
| 3 | Recomendación de destinos de viaje | Red de dos torres | [`modulo3_recomendacion/`](modulo3_recomendacion/) |

**Enlaces**

- Aplicación web: <https://travesia-t03.streamlit.app>
- Reporte técnico (blog): <https://mgtdevnet.github.io/T03_REDES_NEURONALES_/>
- Video promocional: <https://youtu.be/Mb0eSADGFSI>
- Video de contribución individual: <https://youtu.be/yz1VGzQ9hEE>
- Enunciado: [`docs/instrucciones_trabajo_3.pdf`](docs/instrucciones_trabajo_3.pdf)

## 1. Instalación (una sola vez)

Requisitos: **Python 3.12** y Git. Todo corre en CPU; no hace falta GPU.

```bash
git clone https://github.com/MgtDevNet/T03_REDES_NEURONALES_.git
cd T03_REDES_NEURONALES_
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) fija la versión de cada librería y sirve para los tres módulos, la app
y el blog. Instala PyTorch 2.8.0 en su versión para CPU desde el índice oficial de PyTorch.

**Todos los comandos siguientes se ejecutan desde la raíz del repositorio, con el entorno activado.**

## 2. Demostraciones (un comando cada una, menos de 2 minutos)

No necesitan internet ni descargar datos: usan los datos procesados y los modelos que ya están en el
repositorio. Tiempos medidos en un clon limpio, en CPU.

| Módulo | Comando | Tiempo |
|---|---|---|
| 1 · GRU | `python -m modulo1_demanda.src.gru.train --config modulo1_demanda/configs/gru_demo.yaml` | ≈ 6 s |
| 1 · MLP | `python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp_demo.yaml` | ≈ 5 s |
| 2 · Referencia | `python -m modulo2_conduccion.src.train --config modulo2_conduccion/configs/demo.yaml --output salidas/m2_demo` | ≈ 4 s |
| 2 · Redes (CNN y ajuste fino) | `python -m modulo2_conduccion.src.train_cnn todo --config modulo2_conduccion/configs/cnn_demo.yaml --output salidas/m2_redes_demo` | ≈ 25 s |
| 3 · Referencias y dos torres | `python -m modulo3_recomendacion.src.train --config modulo3_recomendacion/configs/demo.yaml` | ≈ 5 s |

Las demos usan pocas épocas y semillas, así que sus métricas **no** son las del informe; sirven para
comprobar que todo el flujo corre.

## 3. Aplicación web

```bash
streamlit run app/Inicio.py        # abre http://localhost:8501
python app/probar_app.py           # pruebas de la app sin navegador
```

La app carga los modelos guardados en `modulo*/models/` y **no reentrena**. Detalles en [`app/README.md`](app/README.md).

## 4. Experimentos completos (los resultados del informe)

| Módulo | Comando | Notas |
|---|---|---|
| 1 | `python -m modulo1_demanda.src.gru.train --config modulo1_demanda/configs/gru.yaml` | 30 semillas (42 a 71); conviene GPU. MLP y DeepAR: [`modulo1_demanda/README.md`](modulo1_demanda/README.md) |
| 1 · Preguntas de negocio | `python -m modulo1_demanda.src.preguntas_negocio` | Flota, conductores, costos y temporada alta |
| 2 · Referencia | `python -m modulo2_conduccion.src.prepare` y luego `python -m modulo2_conduccion.src.train --config modulo2_conduccion/configs/baseline.yaml` | Requiere el ZIP de datos (ver abajo) |
| 2 · Redes | `python -m modulo2_conduccion.src.train_cnn todo --config modulo2_conduccion/configs/cnn.yaml` y luego `python -m modulo2_conduccion.src.evaluate_cnn --config modulo2_conduccion/configs/cnn.yaml` | Requiere el ZIP; se entrenó en GPU (Colab T4) |
| 3 | `python -m modulo3_recomendacion.src.train --config modulo3_recomendacion/configs/completo.yaml` | ≈ 3 min en CPU; búsqueda + 30 semillas |

**Cambiar parámetros sin editar el código.** Todo se controla desde los YAML de `modulo*/configs/`:
arquitectura, tasa de aprendizaje, regularización, épocas, semillas, cuantiles y parámetros operativos
(`modulo1_demanda/configs/operacion.yaml`), umbral de alerta (`modulo2_conduccion/configs/alertas.yaml`) y K
de las recomendaciones. Los módulos 2 y 3 aceptan además opciones por línea de comandos (`--output`, `--set`;
ver `--help` de cada script).

**Pruebas del módulo 1:** `python -m unittest discover -s modulo1_demanda/tests -p "test_*.py"`.

## 5. Datos

Los datos procesados que usan los modelos **están en el repositorio** (`modulo*/data/processed/`), así que
las demos, la app y los modelos guardados no dependen de internet. Los datos crudos no se suben (pesan más
de lo que GitHub permite) y solo hacen falta para regenerar los procesados:

| Módulo | Fuente | Cómo obtener los datos crudos |
|---|---|---|
| 1 | Superintendencia de Transporte, datos.gov.co (conjunto `eh75-8ah6`) | `python modulo1_demanda/src/extract_data.py`. El conjunto se sigue actualizando: para reproducir el informe, usar el `data/processed/` del repositorio |
| 2 | Multi-Class Driver Behavior Image Dataset, Mendeley Data ([DOI 10.17632/mzb4b6dff3.1](https://doi.org/10.17632/mzb4b6dff3.1)) | Descargar el ZIP y guardarlo como `modulo2_conduccion/data/raw/dataset.zip` (SHA-256 en [`modulo2_conduccion/README.md`](modulo2_conduccion/README.md)) |
| 3 | Travel Recommendation Dataset, Kaggle | Ya está completo en `modulo3_recomendacion/data/` |

## 6. Semillas

| Módulo | Semillas |
|---|---|
| 1 | Semilla base 42; configuración final con 30 semillas (42 a 71) |
| 2 | Partición con semilla 42; referencia repetida con semillas 0 a 29; redes con 10 semillas (0 a 9) |
| 3 | Búsqueda con 3 semillas por configuración; evaluación final con 30 semillas |

Cada YAML de `configs/` documenta sus semillas.

## 7. Reporte técnico (blog)

```bash
python reporte/construir.py                      # genera reporte/blog/index.html
python reporte/construir.py --verificar-enlaces  # además verifica cada DOI y URL
```

El script no genera el blog si hay figuras o tablas sin citar, sin fuente o con referencias inexistentes.
Se publica solo en GitHub Pages con cada cambio en `main`. Detalles en [`reporte/README.md`](reporte/README.md).

## 8. Estructura del repositorio

```
├── requirements.txt           # Entorno único con versiones fijas
├── docs/                      # Enunciado
├── modulo1_demanda/           # Módulo 1: series de tiempo
├── modulo2_conduccion/        # Módulo 2: imágenes
├── modulo3_recomendacion/     # Módulo 3: recomendación
├── app/                       # Aplicación web (Streamlit)
└── reporte/                   # Reporte técnico (blog)
```

Cada módulo tiene la misma estructura interna:

| Carpeta | Contenido |
|---|---|
| `data/processed/` | Datos procesados que usan los modelos (versionados) |
| `data/raw/` | Datos originales (no se suben a Git) |
| `src/` | Preprocesamiento, modelos, entrenamiento e inferencia (`predict.py`, que usa la app) |
| `configs/` | YAML con hiperparámetros, semillas y parámetros operativos |
| `models/` | Modelos entrenados que carga la app |
| `results/` | Métricas, búsquedas de hiperparámetros y resultados por semilla |
| `figures/` | Figuras generadas desde el código |
| `notebooks/` | Exploración y análisis descriptivo |
