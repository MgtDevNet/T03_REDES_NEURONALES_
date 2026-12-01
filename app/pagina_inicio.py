"""Contenido de la página de inicio de TravesIA (la registra app/Inicio.py en el menú).

Los tres módulos tienen el mismo peso: arriba las tres herramientas y cifras de cada una, y luego una
sección por módulo con un resultado real de su modelo guardado (calculado una sola vez y guardado en el
caché del servidor). No hay precios, descuentos ni reseñas inventados.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from PIL import Image

from utils.estilo import (DESTINOS, LEMA, MESES_ES, NOMBRE, NOMBRE_HTML, configurar_pagina, creditos, decimal,
                          en_temporada, fecha_es, galeria, imagen_base64, mapa_destinos, miles, nombre_ruta, portada,
                          tarjeta, temporada_es)
from utils.modulos import ENLACES, cargar_modulo, estado_modulo

configurar_pagina("Inicio")
MES = date.today().month
PAGINA_DEMANDA = "pages/1_Demanda_y_operacion.py"
PAGINA_CONDUCCION = "pages/2_Conduccion_distractiva.py"
PAGINA_DESTINOS = "pages/3_Recomendacion_de_destinos.py"
LISTO = {n: estado_modulo(n)[0] for n in (1, 2, 3)}

RUTA_VITRINA = "11001_76001"            # Bogotá → Cali, la misma ruta que abre la página del módulo 1
FOTO_VITRINA = "talking_phone_2.jpg"    # foto de ejemplo del módulo 2 que dispara la alerta

st.markdown(
    """<style>
    .rumbo-seccion {margin: 1.6rem 0 .2rem 0;}
    .rumbo-seccion h2 {margin: .15rem 0 .35rem 0; font-size: 1.75rem;}
    .rumbo-seccion p {color: #4a5a61; margin: 0 0 .6rem 0;}
    .rumbo-mini {display: flex; gap: .5rem; flex-wrap: wrap; margin: .5rem 0 .9rem 0;}
    .rumbo-mini div {flex: 1 1 85px; background: #eef7f5; border-radius: 12px; padding: .55rem .7rem; text-align: center;}
    .rumbo-mini b {display: block; font-size: 1.3rem; color: #0e7490; line-height: 1.15;}
    .rumbo-mini span {font-size: .8rem; color: #4a5a61;}
    </style>""",
    unsafe_allow_html=True,
)


def encabezado_seccion(numero, titulo, texto):
    st.markdown(
        f'<div class="rumbo-seccion"><span class="rumbo-etiqueta lista">Módulo {numero}</span>'
        f"<h2>{titulo}</h2><p>{texto}</p></div>",
        unsafe_allow_html=True,
    )


def mini_cifras(cifras):
    st.markdown('<div class="rumbo-mini">' + "".join(f"<div><b>{v}</b><span>{t}</span></div>" for v, t in cifras)
                + "</div>", unsafe_allow_html=True)


# --------------------------------------------------------------- resultados reales para la vitrina (en caché)
@st.cache_data(show_spinner="Calculando el pronóstico de ejemplo…")
def vitrina_demanda(ruta_id):
    """Pronóstico futuro de una ruta con la GRU guardada y su flota, igual que en la página del módulo 1."""
    mod1 = cargar_modulo(1)
    from modulo1_demanda.src.flota import dimensionar, dimensionar_corredor, estimar_tiempo_ciclo_horas

    rutas = mod1.cargar_rutas()
    info = rutas[rutas["ruta_id"] == ruta_id].iloc[0]
    f_ini = mod1.ventanas_disponibles()["F1_Abr2026_Futuro"][0]
    pron = mod1.predecir(ruta_id=ruta_id, fecha_inicio=f_ini, horizonte=30)
    hist = mod1.obtener_historia_reciente(ruta_id=ruta_id, fecha_inicio=f_ini, dias=30)
    params = {"tiempo_ciclo_horas": float(estimar_tiempo_ciclo_horas(float(info["dist_linea_recta_km"])))}
    ruta_inv = f"{info['divipola_destino']}_{info['divipola_origen']}"
    try:
        pron_inv = mod1.predecir(ruta_id=ruta_inv, fecha_inicio=f_ini, horizonte=30)
        flota = dimensionar_corredor(pron["p90"], pron_inv["p90"], params=params)
    except (ValueError, KeyError):
        flota = dimensionar(pron["p90"], params=params)
    return {"nombre": nombre_ruta(info["ruta_nombre"]), "n_rutas": len(rutas), "pron": pron, "hist": hist,
            "flota": flota}


@st.cache_data(show_spinner="Analizando la foto de ejemplo…")
def vitrina_conduccion(nombre_foto):
    """Una foto de ejemplo del repositorio analizada con la CNN guardada, más las cifras de prueba del módulo 2."""
    mod2 = cargar_modulo(2)
    base = Path(getattr(mod2, "_BASE", [mod2.ROOT])[0])
    with Image.open(base / "data/processed/ejemplos" / nombre_foto) as imagen:
        foto = imagen.convert("RGB")
    r = mod2.analizar(foto)
    alertas = yaml.safe_load((base / "configs/alertas.yaml").read_text(encoding="utf-8"))
    metadata = json.loads((base / "models/metadata.json").read_text(encoding="utf-8"))
    return {"foto": foto, "superpuesta": r["superpuesta"], "clase": r["clase"], "puntaje": float(r["puntaje"]),
            "alerta": bool(r["alerta"]), "umbral": float(alertas["umbral_recomendado"]),
            "prueba": alertas["prueba_con_umbral_recomendado"],
            "exactitud": float(metadata["metricas_prueba"]["exactitud"])}


def cargar_vitrina(funcion, argumento, n):
    if not LISTO[n]:
        return None
    try:
        return funcion(argumento)
    except Exception:  # la vitrina nunca debe tumbar el inicio: si falla, se muestra solo el texto
        return None


demanda = cargar_vitrina(vitrina_demanda, RUTA_VITRINA, 1)
conduccion = cargar_vitrina(vitrina_conduccion, FOTO_VITRINA, 2)

# ----------------------------------------------------------------------- portada
portada(NOMBRE_HTML, f"{LEMA}. Pronosticamos cuántos viajarán, cuidamos a quien conduce "
        "y te recomendamos tu próximo destino.", "kerala")

# ----------------------------------------------------------------------- tres herramientas
st.markdown("### Tres herramientas, una sola empresa")
st.write(
    f"{NOMBRE} es el sistema inteligente de una empresa de transporte intermunicipal de pasajeros. "
    "Reúne tres herramientas construidas con redes neuronales para tres retos de la empresa: saber cuántas "
    "personas viajarán y con qué buses y conductores atenderlas, detectar a tiempo cuándo un conductor maneja "
    "distraído, y ofrecer a cada cliente destinos de viaje que le gusten, empezando por una nueva línea de "
    "turismo en India."
)
modulos = [
    (1, "terminal", "Demanda y operación",
     "Elige una ruta y mira cuántos pasajeros se esperan en los próximos 30 días, y cuántos buses y "
     "conductores se necesitan para atenderlos.", PAGINA_DEMANDA),
    (2, "conductor", "Conducción segura",
     "Sube la foto de un conductor y descubre si maneja distraído, con qué seguridad lo dice el modelo "
     "y en qué parte de la imagen se fijó.", PAGINA_CONDUCCION),
    (3, "taj_mahal", "Destinos para ti",
     "Elige un cliente o cuéntanos qué te gusta, y te recomendamos lugares de India para tu próximo viaje.",
     PAGINA_DESTINOS),
]
columnas = st.columns(3, gap="medium")
for col, (n, img, titulo, texto, pagina) in zip(columnas, modulos):
    with col:
        tarjeta(img, titulo, texto, "Disponible" if LISTO[n] else "En construcción", "lista" if LISTO[n] else "obra")
        st.page_link(pagina, label=f"Ir a {titulo.lower()}", icon=":material/arrow_forward:", disabled=not LISTO[n])

# ----------------------------------------------------------------------- cifras de los tres módulos
cifras = []
if demanda:
    cifras.append((miles(demanda["n_rutas"]), "rutas intermunicipales", "con pronóstico a 30 días"))
if conduccion:
    cifras.append((f"{conduccion['prueba']['sensibilidad_alerta'] * 100:.0f} %", "de las distracciones detectadas",
                   "en fotos de prueba"))
cifras += [("999", "viajeros en nuestros datos", "para recomendar destinos"),
           ("3", "herramientas con inteligencia artificial", "una por cada reto")]
st.markdown(
    '<div class="rumbo-cifras" style="margin-top:1.4rem">'
    + "".join(f'<div class="rumbo-cifra"><b>{v}</b><span>{t}</span><small>{d}</small></div>' for v, t, d in cifras)
    + "</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------- módulo 1: demanda y operación
encabezado_seccion(1, "Planea tu operación",
                   "Cuántos pasajeros viajarán por cada ruta en los próximos 30 días, con un rango de lo que podría "
                   "pasar, y cuántos buses, conductores y pesos hacen falta para atenderlos.")
with st.container(border=True, key="caja_m1"):
    if demanda:
        pron, hist, flota = demanda["pron"], demanda["hist"], demanda["flota"]
        texto, grafico = st.columns([1.15, 1.6], gap="large")
        with texto:
            st.markdown(f"**{demanda['nombre']}**  \n"
                        f"Pronóstico del {fecha_es(pron['fecha'].iloc[0])} al {fecha_es(pron['fecha'].iloc[-1])}, "
                        "planeando con P90 (una demanda que solo se supera 1 de cada 10 días).")
            mini_cifras([
                (miles(pron["p90"].sum()), "pasajeros en 30 días"),
                (str(int(flota["vehiculos"].max())), "buses el día pico"),
                (f"${decimal(flota['costo_total_cop'].mean() / 1e6)} M", "costo por día (COP)"),
            ])
            st.page_link(PAGINA_DEMANDA, label="Planear otra ruta", icon=":material/arrow_forward:")
        with grafico:
            fechas = pd.to_datetime(pron["fecha"])
            fig = go.Figure()
            if not hist.empty:
                fig.add_trace(go.Scatter(x=pd.to_datetime(hist["fecha"]), y=hist["pasajeros_origen"], mode="lines",
                                         name="Real (30 días previos)", line=dict(color="#94a3b8", width=2),
                                         hovertemplate="%{y:,.0f} pax<extra>Real</extra>"))
            fig.add_trace(go.Scatter(x=fechas, y=pron["p90"], mode="lines", line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fechas, y=pron["p10"], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(14,116,144,.18)", name="Rango probable [P10–P90]",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fechas, y=pron["p50"], mode="lines", name="Pronóstico (P50)",
                                     line=dict(color="#0e7490", width=2.6),
                                     hovertemplate="%{y:,.0f} pax<extra>P50</extra>"))
            fig.add_vline(x=fechas.iloc[0], line_width=1.2, line_dash="dot", line_color="#475569")
            fig.update_layout(height=290, margin=dict(l=8, r=8, t=10, b=8), template="plotly_white",
                              hovermode="x unified", separators=",.", yaxis_title="Pasajeros / día",
                              xaxis=dict(tickformat="%d/%m", hoverformat="%d/%m/%Y"),
                              legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.write("Elige una ruta y mira cuántos pasajeros se esperan en los próximos 30 días.")
        st.page_link(PAGINA_DEMANDA, label="Ir a demanda y operación", icon=":material/arrow_forward:",
                     disabled=not LISTO[1])

# ----------------------------------------------------------------------- módulo 2: conducción segura
encabezado_seccion(2, "Viaja seguro",
                   "Una cámara en la cabina reconoce cuándo el conductor maneja distraído (si escribe en el celular, "
                   "habla por teléfono o hace otra actividad riesgosa) y genera una alerta a tiempo.")
with st.container(border=True, key="caja_m2"):
    if conduccion:
        texto, fotos = st.columns([1.15, 1.6], gap="large")
        with texto:
            clase = {"safe_driving": "conducción segura", "turning": "girando", "texting_phone": "escribiendo en el teléfono",
                     "talking_phone": "hablando por teléfono", "other_activities": "otra actividad riesgosa"}.get(
                conduccion["clase"], conduccion["clase"])
            if conduccion["alerta"]:
                st.error(f"**Alerta: {clase}.** Riesgo {decimal(conduccion['puntaje'], 2)} "
                         f"(umbral {decimal(conduccion['umbral'], 2)}).", icon=":material/warning:")
            else:
                st.success(f"**Sin alerta: {clase}.** Riesgo {decimal(conduccion['puntaje'], 2)}.",
                           icon=":material/check_circle:")
            prueba = conduccion["prueba"]
            mini_cifras([
                (f"{prueba['sensibilidad_alerta'] * 100:.0f} %", "distracciones detectadas"),
                (f"{prueba['precision_alerta'] * 100:.0f} %", "alertas acertadas"),
                (f"{conduccion['exactitud'] * 100:.0f} %", "actividad bien reconocida"),
            ])
            st.page_link(PAGINA_CONDUCCION, label="Prueba con otra foto", icon=":material/shield:")
        with fotos:
            izq, der = st.columns(2, gap="small")
            izq.image(conduccion["foto"], caption="Foto de ejemplo", width="stretch")
            der.image(conduccion["superpuesta"], caption="En qué se fijó el modelo (Grad-CAM)", width="stretch")
    else:
        st.markdown(
            f'<div class="rumbo-seguro" style="margin:0"><img src="data:image/jpeg;base64,{imagen_base64("conductor")}" '
            'alt="Puesto del conductor"><div class="cuerpo"><span class="rumbo-etiqueta obra">Próximamente</span>'
            "<p>Lo construye el módulo 2 de TravesIA con una red neuronal entrenada con fotos de conductores.</p>"
            "</div></div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------- módulo 3: destinos para ti
encabezado_seccion(3, "Destinos para ti",
                   "Te recomendamos lugares de India según lo que te gusta y lo que eligieron viajeros parecidos a ti.")
izq, der = st.columns([1, 2], gap="large")
with izq:
    elegido = st.selectbox("Destino", list(DESTINOS), index=None, placeholder="¿A dónde quieres ir?",
                           label_visibility="collapsed")
    st.page_link(PAGINA_DESTINOS, label="O deja que te recomendemos", icon=":material/auto_awesome:")
with der:
    if elegido:
        d = DESTINOS[elegido]
        etiqueta = "En temporada" if en_temporada(d["temporada"], MES) else "Fuera de temporada"
        tarjeta(d["img"], elegido, f'{d["texto"]}<br><b>{d["tipo"]}</b> · {d["estado"]} · '
                f'mejor época: {temporada_es(d["temporada"])}', etiqueta,
                "lista" if etiqueta == "En temporada" else "obra")
    else:
        st.caption("Elige un destino para ver su ficha, o pasa a «Destinos para ti» para recibir recomendaciones "
                   "según lo que te gusta.")
galeria()
st.caption("Desliza hacia el lado para ver todos los destinos.")

st.markdown(
    f'<div class="rumbo-promo"><img src="data:image/jpeg;base64,{imagen_base64("kerala")}" alt="Kerala Backwaters">'
    '<div class="cuerpo"><span class="rumbo-etiqueta vuelve">Destino del mes · diciembre</span>'
    '<h2>Kerala Backwaters</h2>'
    '<p>Navega entre palmeras en una casa flotante. Nuestro modelo la recomienda en primer lugar a los viajeros '
    'de «naturaleza y aventura» y de «ciudad e historia»: en las pruebas, uno de cada cuatro de ellos eligió Kerala '
    'para su siguiente viaje.</p>'
    '<span class="rumbo-chip">Naturaleza</span><span class="rumbo-chip">Casas flotantes</span>'
    f'<span class="rumbo-chip">Temporada: {temporada_es("Sep-Mar")}</span>'
    '<p class="rumbo-credito" style="margin-top:.6rem">Elegido con la pregunta de negocio 3 del informe del '
    'módulo 3 (datos sintéticos).</p></div></div>', unsafe_allow_html=True)

with st.expander(f"Destinos destacados de {MESES_ES[MES - 1]} y mapa", icon=":material/map:"):
    tipos = ["Todos"] + sorted({d["tipo"] for d in DESTINOS.values()})
    for pestana, tipo in zip(st.tabs(tipos), tipos):
        with pestana:
            lista = [(n, d) for n, d in DESTINOS.items() if tipo == "Todos" or d["tipo"] == tipo]
            lista.sort(key=lambda x: not en_temporada(x[1]["temporada"], MES))  # primero los que están en temporada
            for fila in range(0, len(lista), 3):
                cols = st.columns(3, gap="medium")
                for col, (nombre, d) in zip(cols, lista[fila:fila + 3]):
                    with col:
                        temporada = en_temporada(d["temporada"], MES)
                        tarjeta(d["img"], nombre, f'{d["texto"]}<br><small>Mejor época: '
                                f'{temporada_es(d["temporada"])}</small>',
                                "En temporada" if temporada else "Fuera de temporada", "lista" if temporada else "obra")
    st.pydeck_chart(mapa_destinos(), height=460)
    st.caption("Pasa el cursor sobre un punto para ver su tipo y su mejor época. Contorno de India: Natural Earth "
               "(dominio público), límites aproximados.")

# ----------------------------------------------------------------------- cómo lo construimos
st.markdown("### ¿Cómo lo construimos?")
pasos = st.columns(3, gap="medium")
textos = [
    ("Datos públicos", "Cada módulo parte de un conjunto de datos público: la operación de las terminales "
     "de Colombia, fotos de conductores y un catálogo de viajes (este último, sintético)."),
    ("Comparaciones justas", "Cada red neuronal se compara con modelos más simples, con los mismos datos y 30 "
     "repeticiones, para saber si de verdad aporta algo."),
    ("IA verificada", "Usamos asistentes de inteligencia artificial, pero comprobamos cada cifra y cada referencia, "
     "y documentamos los errores que encontramos."),
]
for col, (titulo, texto) in zip(pasos, textos):
    col.markdown(f'<div class="rumbo-paso"><b>{titulo}</b><br>{texto}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------- pie de página
enlaces_html = "<br>".join(f'<a href="{u}" target="_blank">{n}</a>' if u else f"{n} (próximamente)"
                           for n, u in ENLACES.items())
st.markdown(
    '<div class="rumbo-pie">'
    f'<div class="col"><b style="font-size:1.25rem">{NOMBRE_HTML}</b><br>{LEMA}.<br><br>'
    'Trabajo 3 · Redes neuronales y algoritmos bioinspirados<br>Universidad Nacional de Colombia · Facultad de Minas'
    ' · 2026-02</div>'
    '<div class="col"><b>Explora</b><br><a href="Demanda_y_operacion" target="_self">Demanda y operación</a><br>'
    '<a href="Conduccion_distractiva" target="_self">Conducción segura</a><br>'
    '<a href="Recomendacion_de_destinos" target="_self">Destinos para ti</a></div>'
    f'<div class="col"><b>El proyecto</b><br>{enlaces_html}</div>'
    '</div>', unsafe_allow_html=True)
st.write("")
creditos(["kerala", "taj_mahal", "goa", "jaipur", "leh_ladakh", "terminal", "conductor"])
