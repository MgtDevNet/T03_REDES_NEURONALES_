"""Módulo 2: clasificación de conducción distractiva.

Usa modulo2_conduccion/src/predict.py (escrito por el módulo 2): `analizar(imagen)` devuelve las
probabilidades, la decisión de alerta y el mapa Grad-CAM. Necesita los archivos que genera su
evaluate_cnn.py: models/metadata.json, el .pt del modelo, configs/alertas.yaml, results/umbrales.csv
y fotos de ejemplo en data/processed/ejemplos/. Mientras falten, la página lo indica.
"""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # carpeta app/, para importar utils

from utils.estilo import configurar_pagina, creditos, portada  # noqa: E402
from utils.modulos import cargar_modulo, estado_modulo  # noqa: E402

configurar_pagina("Conducción segura")
portada("Conducción segura", "Detectar a tiempo cuándo un conductor maneja distraído.", "conductor")

CLASES_ES = {"safe_driving": "Conducción segura", "turning": "Girando", "texting_phone": "Escribiendo en el teléfono",
             "talking_phone": "Hablando por teléfono", "other_activities": "Otras actividades riesgosas"}
FORMATOS = ["jpg", "jpeg", "png"]


def en_construccion(detalle):
    st.info(f"🛠️ Este módulo está en construcción. {detalle}")
    st.markdown(
        "Cuando esté listo, esta página permitirá subir una imagen y ver la clase asignada, la probabilidad de "
        "cada clase, la decisión de alerta según el umbral elegido y el mapa de interpretabilidad (Grad-CAM).")
    creditos(["conductor"])
    st.stop()


listo, mensaje = estado_modulo(2)
if not listo:
    en_construccion(mensaje)
predict = cargar_modulo(2)
BASE = Path(getattr(predict, "_BASE", [predict.ROOT])[0])  # carpeta con models/, configs/, results/ y data/

# ¿Están los archivos que genera evaluate_cnn.py?
faltan = [r for r in ("models/metadata.json", "configs/alertas.yaml", "results/umbrales.csv") if not (BASE / r).exists()]
try:
    if not faltan:
        predict._cargar()  # carga el modelo una vez (queda en caché)
except FileNotFoundError as e:
    faltan.append(f"el modelo indicado en metadata.json ({Path(e.filename).name})")
if faltan:
    en_construccion("Faltan estos archivos del módulo 2: " + ", ".join(f"`{f}`" for f in faltan) + ".")

ALERTAS = yaml.safe_load((BASE / "configs/alertas.yaml").read_text(encoding="utf-8"))
CURVA = pd.read_csv(BASE / "results/umbrales.csv")
EJEMPLOS = sorted(p for p in (BASE / "data/processed/ejemplos").glob("*") if p.suffix.lower().lstrip(".") in FORMATOS)


@st.cache_data(show_spinner="Analizando la imagen…")
def analizar(bytes_imagen):
    return predict.analizar(Image.open(io.BytesIO(bytes_imagen)))


def nombre_ejemplo(ruta):
    clase = next((c for c in CLASES_ES if ruta.stem.startswith(c)), None)
    return f"{CLASES_ES[clase]} ({ruta.stem.rsplit('_', 1)[-1]})" if clase else ruta.stem


st.write("Elige una foto de ejemplo o sube la tuya: el modelo dice qué está haciendo el conductor, si eso amerita "
         "una alerta y en qué parte de la imagen se fijó para decidirlo.")
opciones = (["Usar una foto de ejemplo"] if EJEMPLOS else []) + ["Subir mi foto"]
fuente = st.radio("Imagen", opciones, horizontal=True, label_visibility="collapsed")
if fuente == "Usar una foto de ejemplo":
    ruta = st.selectbox("Foto de ejemplo", EJEMPLOS, format_func=nombre_ejemplo)
    datos = ruta.read_bytes()
else:
    archivo = st.file_uploader("Sube una foto del conductor", type=FORMATOS)
    if archivo is None:
        st.caption("La foto no se guarda: solo se usa para el análisis.")
        creditos(["conductor"])
        st.stop()
    datos = archivo.getvalue()

r = analizar(datos)
umbral = st.slider("Umbral de alerta", 0.0, 1.0, float(ALERTAS["umbral_recomendado"]), 0.01,
                   help="Se alerta si la probabilidad de las clases riesgosas supera este valor. "
                        f"El umbral recomendado por el módulo 2 es {ALERTAS['umbral_recomendado']:.2f}.")
alerta = r["puntaje"] >= umbral

foto, resultado = st.columns([1.15, 1], gap="large")
with foto:
    original, mapa = st.tabs(["Foto", "En qué se fijó el modelo (Grad-CAM)"])
    original.image(Image.open(io.BytesIO(datos)), width="stretch")
    mapa.image(r["superpuesta"], width="stretch",
               caption="Las zonas rojas y amarillas son las que más pesaron en la decisión.")
with resultado:
    if alerta:
        st.error(f"🚨 **Alerta: posible distracción** (puntaje {r['puntaje']:.2f} ≥ umbral {umbral:.2f})")
    else:
        st.success(f"✅ **Sin alerta** (puntaje {r['puntaje']:.2f} < umbral {umbral:.2f})")
    st.markdown(f"**Lo que ve el modelo:** {CLASES_ES.get(r['clase'], r['clase'])}")
    probs = pd.DataFrame({"Clase": [CLASES_ES.get(c, c) for c in r["probabilidades"]],
                          "Probabilidad": list(r["probabilidades"].values()),
                          "¿Genera alerta?": ["sí" if c in ALERTAS["clases_con_alerta"] else "no"
                                              for c in r["probabilidades"]]}).sort_values("Probabilidad", ascending=False)
    st.dataframe(probs, hide_index=True, width="stretch",
                 column_config={"Probabilidad": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})

st.markdown("#### ¿Qué pasa con otros umbrales?")
fila = CURVA.iloc[(CURVA.umbral - umbral).abs().argmin()]
c1, c2 = st.columns(2)
c1.metric("Falsas alarmas por cada 1000 imágenes", f"{fila.falsas_alarmas_x1000:.0f}")
c2.metric("Distracciones no detectadas por cada 1000 imágenes", f"{fila.no_detectadas_x1000:.0f}")
st.line_chart(CURVA.set_index("umbral")[["falsas_alarmas_x1000", "no_detectadas_x1000"]]
              .rename(columns={"falsas_alarmas_x1000": "Falsas alarmas", "no_detectadas_x1000": "No detectadas"}),
              x_label="Umbral", y_label="Por cada 1000 imágenes")
st.caption("Medido en el conjunto de prueba del módulo 2. Subir el umbral reduce las falsas alarmas pero deja pasar "
           "más distracciones; el módulo 2 eligió el umbral que minimiza el costo de ambos errores.")

with st.expander("¿Cómo funciona?"):
    st.markdown(
        f"- **Clases que generan alerta:** {', '.join(CLASES_ES.get(c, c) for c in ALERTAS['clases_con_alerta'])}.\n"
        f"- **Por qué:** {ALERTAS.get('justificacion', '')}\n"
        "- **El mapa Grad-CAM** muestra qué zonas de la imagen usó la red para decidir: sirve para comprobar que mira "
        "al conductor y al teléfono, y no al fondo del vehículo.")
creditos(["conductor"])
