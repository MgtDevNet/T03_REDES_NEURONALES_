# Aplicación web

Integra los tres módulos usando los **modelos guardados, sin reentrenar**, y debe poder
levantarse localmente con un solo comando y estar publicada (link requerido).

```
app/
├── Inicio.py         # Punto de entrada: menú de páginas
├── pagina_inicio.py  # Contenido del inicio
├── pages/    # Una página por módulo (demanda, conducción, recomendación)
├── utils/    # Carga de modelos y funciones compartidas
└── assets/   # Logos, imágenes de ejemplo, estilos
```

La app solo importa las funciones de inferencia de cada módulo:

| Módulo | Importa de                              | Funciones                                   |
|--------|-----------------------------------------|---------------------------------------------|
| 1      | `modulo1_demanda/src/predict.py`, `flota.py` | `predecir`, `dimensionar`                   |
| 2      | `modulo2_conduccion/src/predict.py`     | `predecir`, `gradcam`                       |
| 3      | `modulo3_recomendacion/src/predict.py`  | `recomendar_usuario`, `recomendar_perfil_nuevo`, `historial` |

Debe incluir enlaces al reporte técnico, al video promocional y a los videos de
contribución individual.

## Publicada

**https://travesia-t03.streamlit.app** (Streamlit Community Cloud, rama `main`, archivo principal
`app/Inicio.py`, **Python 3.12**). Se vuelve a publicar sola con cada push a `main`.
Al crearla hay que elegir Python 3.12 en «Advanced settings»: con la versión por defecto (3.14)
falla la instalación porque torch 2.8.0 no existe para 3.14, y la versión no se puede cambiar
después (hay que borrar y volver a crear la app).

## Cómo levantarla (un solo comando)

Desde la raíz del repositorio, con el entorno activado:

```bash
python -m pip install -r app/requirements.txt   # solo la primera vez
streamlit run app/Inicio.py
```

Pruebas sin navegador: `python app/probar_app.py`.

## Estado (2026-12-01)

| Página | Estado |
|---|---|
| `Inicio.py` | Punto de entrada: arma el menú (`st.navigation`) con los títulos de cada página y sus íconos. |
| `pagina_inicio.py` | Listo. Los tres módulos al mismo nivel: tarjetas, cifras y una sección por módulo con un resultado real de su modelo (pronóstico de Bogotá → Cali y una foto analizada); enlaces (faltan videos). |
| `pages/1_Demanda_y_operacion.py` | Listo. Pronóstico a 30 días con la GRU guardada (`gru_global.pt`, mejor semilla en validación), 30 días anteriores frente a lo real, flota, conductores y costos; gráficos Plotly y descarga CSV. |
| `pages/2_Conduccion_distractiva.py` | Listo. Clasifica una foto de ejemplo o subida, marca el umbral de alerta y muestra Grad-CAM y el desempeño del modelo. |
| `pages/3_Recomendacion_de_destinos.py` | Listo. Cliente existente (historial + K lugares) y cliente nuevo (formulario de preferencias), con el modelo guardado. |

Cada página detecta sola si existe el `predict.py` de su módulo con las funciones del contrato
(`utils/modulos.py`); si falta, muestra «en construcción». Cada módulo agrega sus dependencias a
`app/requirements.txt` (el módulo 1 necesita `plotly` y `pyarrow`).
