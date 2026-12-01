"""Módulo 2: clasificación de conducción distractiva.

Usa modulo2_conduccion/src/predict.py (escrito por el módulo 2): `analizar(imagen)` devuelve las
probabilidades, la decisión de alerta y el mapa Grad-CAM. Necesita los archivos que genera su
evaluate_cnn.py: models/metadata.json, el .pt del modelo, configs/alertas.yaml, results/umbrales.csv
y fotos de ejemplo en data/processed/ejemplos/. Mientras falten, la página lo indica.
"""

import io
import json
import sys
from pathlib import Path

import altair as alt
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
    st.info(f"Este módulo está en construcción. {detalle}", icon=":material/construction:")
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
def analizar_ejemplo(ruta):
    """Solo las fotos de ejemplo del repositorio van al caché compartido del servidor."""
    with Image.open(ruta) as imagen:
        return predict.analizar(imagen)


def analizar_subida(archivo):
    """Las fotos que sube el usuario NO van al caché compartido: el resultado vive solo en su sesión
    (lo reemplaza la siguiente foto y se borra al cerrar la pestaña) y nada se escribe en disco."""
    guardado = st.session_state.get("m2_subida")
    if guardado is None or guardado[0] != archivo.file_id:
        with st.spinner("Analizando la imagen…"):
            st.session_state["m2_subida"] = (archivo.file_id, predict.analizar(Image.open(io.BytesIO(archivo.getvalue()))))
    return st.session_state["m2_subida"][1]


def nombre_ejemplo(ruta):
    clase = next((c for c in CLASES_ES if ruta.stem.startswith(c)), None)
    return f"{CLASES_ES[clase]} ({ruta.stem.rsplit('_', 1)[-1]})" if clase else ruta.stem


st.write("Elige una foto de ejemplo o sube la tuya: el modelo dice qué está haciendo el conductor, si eso amerita "
         "una alerta y en qué parte de la imagen se fijó para decidirlo.")
opciones = (["Usar una foto de ejemplo"] if EJEMPLOS else []) + ["Subir mi foto"]
fuente = st.radio("Imagen", opciones, horizontal=True, label_visibility="collapsed")
if fuente == "Usar una foto de ejemplo":
    ruta = st.selectbox("Foto de ejemplo", EJEMPLOS, format_func=nombre_ejemplo)
    st.session_state.pop("m2_subida", None)  # al volver a los ejemplos se descarta el resultado de la foto subida
    datos = ruta.read_bytes()
    r = analizar_ejemplo(str(ruta))
else:
    archivo = st.file_uploader("Sube una foto del conductor", type=FORMATOS)
    if archivo is None:
        st.session_state.pop("m2_subida", None)
        st.caption("La foto no se guarda: solo se usa para el análisis mientras tienes esta página abierta.")
        creditos(["conductor"])
        st.stop()
    datos = archivo.getvalue()
    r = analizar_subida(archivo)
    st.caption("El modelo se entrenó con fotos de conductores de carros y buses tomadas con celular en Dhaka "
               "(Bangladesh). Con cámaras, cabinas o encuadres muy distintos puede equivocarse más.")

umbral = st.slider("Umbral de alerta", 0.0, 1.0, float(ALERTAS["umbral_recomendado"]), 0.01,
                   help="Se alerta si la probabilidad de las clases riesgosas supera este valor. "
                        f"El umbral recomendado por el módulo 2 es {ALERTAS['umbral_recomendado']:.2f}.")
alerta = r["puntaje"] >= umbral
clase_es = CLASES_ES.get(r["clase"], r["clase"])
if alerta:
    st.error(f"### Alerta: posible distracción\nEl modelo ve: **{clase_es}**. Puntaje de riesgo {r['puntaje']:.2f}, "
             f"igual o mayor que el umbral {umbral:.2f}.", icon=":material/warning:")
else:
    st.success(f"### Sin alerta\nEl modelo ve: **{clase_es}**. Puntaje de riesgo {r['puntaje']:.2f}, "
               f"menor que el umbral {umbral:.2f}.", icon=":material/check_circle:")

foto, resultado = st.columns(2, gap="large")
with foto:
    original, mapa = st.tabs(["Foto", "En qué se fijó el modelo (Grad-CAM)"])
    original.image(Image.open(io.BytesIO(datos)), width="stretch")
    mapa.image(r["superpuesta"], width="stretch",
               caption="Las zonas rojas y amarillas son las que más pesaron en la decisión.")
with resultado:
    st.markdown("#### Probabilidad de cada clase")
    probs = pd.DataFrame({"Clase": [CLASES_ES.get(c, c) for c in r["probabilidades"]],
                          "Probabilidad": list(r["probabilidades"].values()),
                          "¿Genera alerta?": ["Sí" if c in ALERTAS["clases_con_alerta"] else "No"
                                              for c in r["probabilidades"]]}).sort_values("Probabilidad", ascending=False)
    st.dataframe(probs, hide_index=True, width="stretch", height=35 * (len(probs) + 1) + 3,  # todas las filas, sin desplazamiento
                 column_config={
                     "Clase": st.column_config.TextColumn(width="medium"),
                     "Probabilidad": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1,
                                                                     width="medium"),
                     "¿Genera alerta?": st.column_config.TextColumn(width="small")})
    st.caption(f"Puntaje de riesgo = suma de las clases que generan alerta = **{r['puntaje']:.2f}**.")

st.markdown("#### ¿Qué pasa con otros umbrales?")
fila = CURVA.iloc[(CURVA.umbral - umbral).abs().argmin()]
metricas = [("Falsas alarmas por cada 1000 imágenes", f"{fila.falsas_alarmas_x1000:.0f}"),
            ("Distracciones no detectadas por cada 1000 imágenes", f"{fila.no_detectadas_x1000:.0f}")]
if "sensibilidad_alerta" in CURVA:
    metricas.append(("Distracciones que detecta la alerta", f"{fila.sensibilidad_alerta:.0%}"))
if "precision_alerta" in CURVA:
    metricas.append(("Alertas que son correctas", f"{fila.precision_alerta:.0%}"))
for col, (nombre, valor) in zip(st.columns(len(metricas)), metricas):
    col.metric(nombre, valor)

curva = CURVA.melt("umbral", ["falsas_alarmas_x1000", "no_detectadas_x1000"], "Error", "Por cada 1000 imágenes")
curva["Error"] = curva["Error"].map({"falsas_alarmas_x1000": "Falsas alarmas",
                                     "no_detectadas_x1000": "Distracciones no detectadas"})
lineas = alt.Chart(curva).mark_line().encode(
    x=alt.X("umbral:Q", title="Umbral"), y=alt.Y("Por cada 1000 imágenes:Q"),
    color=alt.Color("Error:N", scale=alt.Scale(range=["#c0392b", "#2c3e50"]), legend=alt.Legend(orient="top", title=None)),
    tooltip=["umbral", "Error", "Por cada 1000 imágenes"])
marcas = pd.DataFrame({"umbral": [float(ALERTAS["umbral_recomendado"]), umbral],
                       "Marca": ["Recomendado", "Elegido"]})
reglas = alt.Chart(marcas).mark_rule(strokeDash=[5, 4]).encode(
    x="umbral:Q", color=alt.value("#7f8c8d"), tooltip=["Marca", "umbral"])
etiquetas = alt.Chart(marcas).mark_text(align="left", dx=4, dy=-6, color="#7f8c8d").encode(
    x="umbral:Q", y=alt.value(0), text="Marca:N")
st.altair_chart(lineas + reglas + etiquetas, width="stretch")
st.caption("Medido en el conjunto de prueba del módulo 2. Subir el umbral reduce las falsas alarmas pero deja pasar "
           "más distracciones; el módulo 2 eligió el umbral que minimiza el costo de ambos errores.")

# --------------------------------------------------------------- desempeño reportado por el módulo 2
META = json.loads((BASE / "models/metadata.json").read_text(encoding="utf-8"))
COMPARACION = BASE / "results/comparacion_modelos.csv"
NOMBRES_MODELO = {"regresion_logistica": "Regresión logística (referencia)", "scratch": "Red convolucional propia",
                  "transfer": "Red preentrenada con ajuste fino"}
if META.get("metricas_prueba") or COMPARACION.exists():
    with st.expander("¿Qué tan bien funciona el modelo?"):
        if META.get("metricas_prueba"):
            m = META["metricas_prueba"]
            arq = META.get("arquitectura", "")
            st.markdown(f"Modelo usado en esta página: **{arq}** ({META.get('archivo', '')}). En las imágenes de "
                        f"prueba acierta el **{m['exactitud']:.0%}** de las veces y su F1 macro es **{m['f1_macro']:.2f}**.")
        if COMPARACION.exists():
            t = pd.read_csv(COMPARACION)
            tabla = pd.DataFrame({
                "Modelo": t["modelo"].map(NOMBRES_MODELO).fillna(t["modelo"]),
                "Exactitud en prueba": t["test_accuracy"],
                "F1 macro en prueba": t["test_f1_macro"],
                "F1 entre semillas (media)": t.get("test_f1_media_semillas"),
                "F1 entre semillas (desv. estándar)": t.get("test_f1_std_semillas"),
                "Parámetros entrenables": t["parametros_entrenables"],
            })
            st.dataframe(tabla, hide_index=True, width="stretch", column_config={
                "Exactitud en prueba": st.column_config.NumberColumn(format="percent"),
                **{c: st.column_config.NumberColumn(format="%.3f") for c in
                   ("F1 macro en prueba", "F1 entre semillas (media)", "F1 entre semillas (desv. estándar)")},
                "Parámetros entrenables": st.column_config.NumberColumn(format="localized")})
            st.caption("Cifras del módulo 2 (`results/comparacion_modelos.csv`). El F1 macro promedia el F1 de las "
                       "cinco clases, así que pesa igual a todas.")

with st.expander("¿Cómo funciona?"):
    st.markdown(
        f"- **Clases que generan alerta:** {', '.join(CLASES_ES.get(c, c) for c in ALERTAS['clases_con_alerta'])}.\n"
        f"- **Por qué:** {ALERTAS.get('justificacion', '')}\n"
        "- **El mapa Grad-CAM** muestra qué zonas de la imagen usó la red para decidir: sirve para comprobar que mira "
        "al conductor y al teléfono, y no al fondo del vehículo.")
creditos(["conductor"])
