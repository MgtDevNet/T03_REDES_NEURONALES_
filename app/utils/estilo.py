"""Identidad visual de la app «TravesIA»: nombre, logo, imágenes, estilos y créditos.

Las imágenes están en app/assets/img/ (descargadas una vez de Wikimedia Commons, con licencia
libre; ver app/assets/CREDITOS.md), así que la app no depende de internet.
"""

import base64
from pathlib import Path

import pandas as pd

import streamlit as st

APP = Path(__file__).resolve().parents[1]
ASSETS = APP / "assets"
NOMBRE = "TravesIA"
NOMBRE_HTML = 'Traves<span style="color:#f97366">IA</span>'  # la «IA» resaltada en coral
LEMA = "Viaja con inteligencia"
LOGO = ASSETS / "logo.svg"

IMAGENES = {
    "taj_mahal": ("Taj Mahal Tomb at sunrise", "MarcBW", "CC BY-SA 3.0",
                  "https://commons.wikimedia.org/wiki/File:Taj_Mahal_Tomb_at_sunrise.JPG"),
    "goa": ("Palolem Beach, South Goa", "iMahesh", "CC BY-SA 4.0",
            "https://commons.wikimedia.org/wiki/File:Palolem_Beach,_South_Goa.jpg"),
    "jaipur": ("East facade Hawa Mahal Jaipur (July 2022)", "Chainwit.", "CC BY-SA 4.0",
               "https://commons.wikimedia.org/wiki/File:East_facade_Hawa_Mahal_Jaipur_from_ground_level_(July_2022)_-_img_01.jpg"),
    "kerala": ("Kerala backwaters, Houseboats, India", "Vyacheslav Argenberg", "CC BY 4.0",
               "https://commons.wikimedia.org/wiki/File:Kerala_backwaters,_Houseboats,_India.jpg"),
    "leh_ladakh": ("Pangong Tso 2", "KennyOMG", "CC BY-SA 4.0", "https://commons.wikimedia.org/wiki/File:Pangong_Tso_2.jpg"),
    "terminal": ("Bogotá Terminal de buses entrada 2", "Felipe Restrepo Acosta", "CC BY-SA 3.0",
                 "https://commons.wikimedia.org/wiki/File:Bogot%C3%A1_Terminal_de_buses_entrada_2.JPG"),
    "conductor": ("Buenos Aires - A 1955 Colectivo", "Jorge Royan", "CC BY-SA 3.0",
                  "https://commons.wikimedia.org/wiki/File:Buenos_Aires_-_A_1955_Colectivo_-_6126.jpg"),
}
MESES = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
            "noviembre", "diciembre"]
# Fichas de los 5 lugares del catálogo (tipo, estado y temporada salen de destinos.csv).
DESTINOS = {
    "Taj Mahal": {"lat": 27.1751, "lon": 78.0421, "img": "taj_mahal", "tipo": "Histórico", "estado": "Uttar Pradesh", "temporada": "Nov-Feb",
                  "texto": "El mausoleo de mármol blanco más famoso del mundo, en la ciudad de Agra."},
    "Goa Beaches": {"lat": 15.01, "lon": 74.0233, "img": "goa", "tipo": "Playa", "estado": "Goa", "temporada": "Nov-Mar",
                    "texto": "Playas de arena dorada y palmeras en la costa occidental de India."},
    "Jaipur City": {"lat": 26.9124, "lon": 75.7873, "img": "jaipur", "tipo": "Ciudad", "estado": "Rajasthan", "temporada": "Oct-Mar",
                    "texto": "La «ciudad rosa», con palacios como el Hawa Mahal y mercados llenos de color."},
    "Kerala Backwaters": {"lat": 9.4981, "lon": 76.3388, "img": "kerala", "tipo": "Naturaleza", "estado": "Kerala", "temporada": "Sep-Mar",
                          "texto": "Canales y lagunas entre palmeras que se recorren en casas flotantes."},
    "Leh Ladakh": {"lat": 34.1526, "lon": 77.5771, "img": "leh_ladakh", "tipo": "Aventura", "estado": "Jammu and Kashmir", "temporada": "Apr-Jun",
                   "texto": "Montañas del Himalaya y lagos de altura como el Pangong, para los más aventureros."},
}


def en_temporada(rango, mes):
    """¿El mes (1–12) está dentro de la mejor época, por ejemplo «Nov-Feb»?"""
    a, b = (MESES[x] for x in rango.split("-"))
    return a <= mes <= b if a <= b else (mes >= a or mes <= b)


def temporada_es(rango):
    a, b = (MESES[x] for x in rango.split("-"))
    return f"{MESES_ES[a - 1]} a {MESES_ES[b - 1]}"


IMAGEN_DE_LUGAR = {"Taj Mahal": "taj_mahal", "Goa Beaches": "goa", "Jaipur City": "jaipur",
                   "Kerala Backwaters": "kerala", "Leh Ladakh": "leh_ladakh"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.rumbo-hero {position: relative; border-radius: 18px; overflow: hidden; height: 330px; margin-bottom: 1.6rem;
             background-size: cover; background-position: center;}
.rumbo-hero::after {content: ""; position: absolute; inset: 0;
                    background: linear-gradient(90deg, rgba(8,47,58,.78) 0%, rgba(8,47,58,.35) 55%, rgba(8,47,58,0) 100%);}
.rumbo-hero .texto {position: absolute; z-index: 1; left: 2.2rem; top: 50%; transform: translateY(-50%);
                    color: #fff; max-width: 560px;}
.rumbo-hero h1 {color: #fff; font-size: 2.6rem; margin: 0 0 .4rem 0; line-height: 1.1;}
.rumbo-hero p {font-size: 1.12rem; margin: 0; opacity: .95;}
.rumbo-tarjeta {background: #fff; border: 1px solid #dcebe8; border-radius: 16px; overflow: hidden; height: 100%;
                box-shadow: 0 2px 10px rgba(14,116,144,.06);}
.rumbo-tarjeta img {width: 100%; height: 170px; object-fit: cover; display: block;}
.rumbo-tarjeta .cuerpo {padding: .9rem 1.1rem 1.1rem 1.1rem;}
.rumbo-tarjeta h3 {margin: 0 0 .35rem 0; font-size: 1.15rem;}
.rumbo-tarjeta p {margin: 0; color: #4a5a61; font-size: .95rem;}
.rumbo-etiqueta {display: inline-block; font-size: .78rem; font-weight: 600; padding: 2px 10px; border-radius: 999px;
                 margin-bottom: .45rem;}
.rumbo-etiqueta.lista {background: #d9f3ee; color: #0b7d70;}
.rumbo-etiqueta.obra {background: #fdf0d8; color: #9a6400;}
.rumbo-etiqueta.vuelve {background: #ffe7e3; color: #b8473a;}
.rumbo-paso {background: #eef7f5; border-radius: 14px; padding: 1rem 1.1rem; height: 100%;}
.rumbo-paso b {color: #0e7490;}
.rumbo-credito {font-size: .78rem; color: #6b7a80;}
.rumbo-cifras {display: flex; gap: 1rem; flex-wrap: wrap; margin: .2rem 0 1.4rem 0;}
.rumbo-cifra {flex: 1 1 160px; background: #eef7f5; border-radius: 14px; padding: .8rem 1rem; text-align: center;}
.rumbo-cifra b {display: block; font-size: 1.7rem; color: #0e7490; line-height: 1.1;}
.rumbo-cifra span {font-size: .88rem; color: #4a5a61;}
.rumbo-cifra small {display: block; font-size: .78rem; color: #6b7a80; margin-top: .15rem;}
.rumbo-promo {display: flex; border-radius: 18px; overflow: hidden; background: #fff7f4; border: 1px solid #fbd9d2;
              margin: .4rem 0 1.6rem 0;}
.rumbo-promo img {width: 46%; object-fit: cover; min-height: 250px;}
.rumbo-promo .cuerpo {padding: 1.4rem 1.6rem;}
.rumbo-promo h2 {margin: .2rem 0 .5rem 0; font-size: 1.7rem;}
.rumbo-promo p {color: #4a5a61; margin: 0 0 .5rem 0;}
.rumbo-chip {display: inline-block; font-size: .8rem; padding: 3px 11px; border-radius: 999px; margin: 0 .3rem .3rem 0;
             background: #fff; border: 1px solid #f3c7bd; color: #b8473a;}
.rumbo-pie {background: #0f3d4a; color: #d9eef0; border-radius: 18px; padding: 1.6rem 1.8rem; margin-top: 2rem;}
.rumbo-pie b {color: #fff;}
.rumbo-pie a {color: #8fe3d6; text-decoration: none;}
.rumbo-pie .col {display: inline-block; vertical-align: top; width: 32%; min-width: 200px; margin-bottom: .6rem;}
.rumbo-galeria {display: flex; gap: .9rem; overflow-x: auto; scroll-snap-type: x mandatory; padding-bottom: .5rem;
                margin-bottom: 1.4rem;}
.rumbo-galeria figure {flex: 0 0 360px; height: 230px; margin: 0; position: relative; border-radius: 16px; overflow: hidden;
                       scroll-snap-align: start;}
.rumbo-galeria img {width: 100%; height: 100%; object-fit: cover; transition: transform .4s;}
.rumbo-galeria figure:hover img {transform: scale(1.05);}
.rumbo-galeria figcaption {position: absolute; left: 0; right: 0; bottom: 0; padding: .7rem .9rem; color: #fff;
                           background: linear-gradient(0deg, rgba(8,47,58,.85), rgba(8,47,58,0)); font-weight: 600;}
.rumbo-galeria figcaption span {display: block; font-weight: 400; font-size: .85rem; opacity: .9;}
.rumbo-seguro {display: flex; border-radius: 18px; overflow: hidden; background: #eef7f5; border: 1px solid #cfe7e2;
               margin: .4rem 0 1.4rem 0;}
.rumbo-seguro img {width: 40%; object-fit: cover; min-height: 220px;}
.rumbo-seguro .cuerpo {padding: 1.3rem 1.6rem;}
.rumbo-seguro h2 {margin: .2rem 0 .5rem 0; font-size: 1.55rem;}
.rumbo-seguro p {color: #4a5a61; margin: 0 0 .5rem 0;}
@media (max-width: 700px) {.rumbo-seguro {flex-direction: column;} .rumbo-seguro img {width: 100%;}}
@media (max-width: 700px) {.rumbo-promo {flex-direction: column;} .rumbo-promo img {width: 100%;}
                           .rumbo-hero h1 {font-size: 2rem;}}
.rumbo-etiqueta svg {width: 1.05em; height: 1.05em; vertical-align: -.18em;}
/* ---------- Fondo de todas las páginas: degradado suave (menta arriba, arena abajo) con una trama de puntos */
[data-testid="stApp"] {
  background:
    url("data:image/svg+xml;base64,__FONDO_VIAJE__") 0 0 / 420px 420px,
    radial-gradient(circle at 96% 4%, rgba(249,115,102,.20) 0, rgba(249,115,102,0) 28%),
    radial-gradient(circle at 18% 92%, rgba(20,184,166,.18) 0, rgba(20,184,166,0) 32%),
    radial-gradient(circle at 60% 45%, rgba(14,116,144,.06) 0, rgba(14,116,144,0) 40%),
    linear-gradient(180deg, #e3f1ee 0%, #f2f8f6 38%, #f9f5ef 100%);
  background-attachment: fixed;
}
[data-testid="stHeader"] {background: transparent;}
/* ---------- Superficies blancas sobre el fondo */
[class*="st-key-caja"] {background: #fff; border-color: #dcebe8 !important; box-shadow: 0 2px 12px rgba(14,116,144,.07);}
[data-testid="stExpander"] details {background: #fff; border-color: #dcebe8;}
[data-testid="stPlotlyChart"] {background: #fff; border: 1px solid #dcebe8; border-radius: 14px; padding: .5rem .4rem;}
[class*="st-key-caja"] [data-testid="stPlotlyChart"] {border: none; padding: 0;}
.rumbo-cifra, .rumbo-paso {background: #fff !important; border: 1px solid #dcebe8; box-shadow: 0 2px 10px rgba(14,116,144,.06);}
/* ---------- Barra lateral: navegación más legible y botón de ocultar siempre a la vista */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f3d4a 0%, #0b2f3a 100%);}
[data-testid="stSidebarNavLink"] {border-radius: 10px; margin: 2px 0; padding: .45rem .8rem;}
[data-testid="stSidebarNavLink"] span {color: #d9eef0; font-size: .98rem;}
[data-testid="stSidebarNavLink"]:hover {background: rgba(255,255,255,.08);}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: rgba(143,227,214,.16); box-shadow: inset 3px 0 0 #f97366;}
[data-testid="stSidebarNavLink"][aria-current="page"] span {color: #fff; font-weight: 600;}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] {
  opacity: 1 !important; visibility: visible !important; border-radius: 8px;}
[data-testid="stSidebarCollapseButton"] button {background: rgba(255,255,255,.10);}
[data-testid="stExpandSidebarButton"] {background: #0f3d4a;}
[data-testid="stExpandSidebarButton"] span {color: #fff !important;}
.rumbo-marca-lateral {margin-top: .4rem;
                      font-size: .82rem; color: #a9cdd0; line-height: 1.5;}
.rumbo-marca-lateral b {color: #fff; font-size: 1.05rem;}
</style>
"""


# Fondo de todas las páginas: un mosaico de 420 × 420 px con dibujos de viaje de un solo color y muy tenues
# (ruta punteada, marcadores, buses, brújula, montañas y olas). Se inserta en el CSS como imagen SVG.
_FONDO_VIAJE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="420" height="420" viewBox="0 0 420 420">
<g fill="none" stroke="#0e7490" stroke-opacity=".13" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M-20 330 C 60 260 120 360 200 290 S 330 170 440 230" stroke-dasharray="2 9" stroke-width="2.4"/>
  <path d="M-20 120 C 50 80 90 150 160 110" stroke-dasharray="2 9" stroke-width="2.4"/>
  <rect x="40" y="200" width="52" height="30" rx="7"/>
  <path d="M40 214 H92 M52 200 V214 M66 200 V214 M80 200 V214"/>
  <circle cx="54" cy="233" r="5"/><circle cx="80" cy="233" r="5"/>
  <circle cx="300" cy="80" r="20"/><path d="M300 64 L306 80 L300 96 L294 80 Z"/>
  <path d="M250 400 L285 350 L305 375 L325 345 L365 400"/>
  <path d="M120 40 q12 -10 24 0 t24 0 t24 0"/><path d="M128 52 q12 -10 24 0 t24 0"/>
</g>
<g fill="#f97366" fill-opacity=".16">
  <path d="M200 262 c-9 0 -16 7 -16 15 c0 12 16 26 16 26 s16 -14 16 -26 c0 -8 -7 -15 -16 -15 z"/>
  <path d="M160 92 c-7 0 -12 5 -12 11 c0 9 12 20 12 20 s12 -11 12 -20 c0 -6 -5 -11 -12 -11 z"/>
</g>
<g fill="#0e7490" fill-opacity=".10"><circle cx="370" cy="300" r="4"/><circle cx="24" cy="30" r="3"/>
  <circle cx="230" cy="180" r="3"/><circle cx="120" cy="390" r="3"/></g>
</svg>"""
CSS = CSS.replace("__FONDO_VIAJE__", base64.b64encode(_FONDO_VIAJE_SVG.encode()).decode())


def ruta_imagen(clave):
    return ASSETS / "img" / f"{clave}.jpg"


def imagen_base64(clave):
    return base64.b64encode(ruta_imagen(clave).read_bytes()).decode()


def configurar_pagina(titulo):
    """Configuración común de cada página: título, ícono, logo en el menú y estilos."""
    st.set_page_config(page_title=f"{titulo} · {NOMBRE}", page_icon=str(LOGO), layout="wide")
    st.logo(str(LOGO), size="large")
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown(
        f'<div class="rumbo-marca-lateral"><b>{NOMBRE_HTML}</b><br>{LEMA}.<br>'
        "Trabajo 3 · Redes neuronales<br>Universidad Nacional de Colombia</div>",
        unsafe_allow_html=True)


def portada(titulo, subtitulo, clave_imagen):
    st.markdown(
        f'<div class="rumbo-hero" style="background-image:url(data:image/jpeg;base64,{imagen_base64(clave_imagen)})">'
        f'<div class="texto"><h1>{titulo}</h1><p>{subtitulo}</p></div></div>',
        unsafe_allow_html=True)


def tarjeta(clave_imagen, titulo, texto, etiqueta=None, clase="lista"):
    etq = f'<span class="rumbo-etiqueta {clase}">{etiqueta}</span><br>' if etiqueta else ""
    st.markdown(
        f'<div class="rumbo-tarjeta"><img src="data:image/jpeg;base64,{imagen_base64(clave_imagen)}" alt="{titulo}">'
        f'<div class="cuerpo">{etq}<h3>{titulo}</h3><p>{texto}</p></div></div>',
        unsafe_allow_html=True)


def creditos(claves):
    """Atribución de las fotos usadas en la página (exigida por sus licencias)."""
    partes = [f'<a href="{IMAGENES[c][3]}" target="_blank">{IMAGENES[c][0]}</a> — {IMAGENES[c][1]} ({IMAGENES[c][2]})'
              for c in claves]
    st.markdown('<p class="rumbo-credito">Fotos de Wikimedia Commons: ' + " · ".join(partes) + ".</p>",
                unsafe_allow_html=True)


def mapa_destinos():
    """Mapa de India con los 5 destinos, dibujado sin mapa base (no depende de internet).

    Contorno: Natural Earth 1:50m (dominio público), guardado en app/assets/india.geojson.
    """
    import json

    import pydeck as pdk

    india = json.loads((ASSETS / "india.geojson").read_text(encoding="utf-8"))
    puntos = [{"nombre": n, "lat": d["lat"], "lon": d["lon"], "tipo": d["tipo"],
               "temporada": temporada_es(d["temporada"])} for n, d in DESTINOS.items()]
    capas = [
        pdk.Layer("GeoJsonLayer", india, stroked=True, filled=True, get_fill_color=[222, 241, 237],
                  get_line_color=[14, 116, 144], line_width_min_pixels=1.2),
        pdk.Layer("ScatterplotLayer", puntos, get_position=["lon", "lat"], get_radius=45000,
                  get_fill_color=[249, 115, 102], get_line_color=[255, 255, 255], stroked=True,
                  line_width_min_pixels=2, pickable=True),
        pdk.Layer("TextLayer", puntos, get_position=["lon", "lat"], get_text="nombre", get_size=15,
                  get_color=[15, 61, 74], get_pixel_offset=[0, -22], font_weight=600),
    ]
    vista = pdk.ViewState(latitude=22.5, longitude=79.5, zoom=3.6, pitch=0)
    return pdk.Deck(layers=capas, initial_view_state=vista, map_style=None, map_provider=None,
                    tooltip={"html": "<b>{nombre}</b><br>{tipo}<br>Mejor época: {temporada}"})


def galeria():
    """Franja de fotos que se desliza de lado (los 5 destinos)."""
    figuras = "".join(
        f'<figure><img src="data:image/jpeg;base64,{imagen_base64(d["img"])}" alt="{n}">'
        f'<figcaption>{n}<span>{d["tipo"]} · {d["estado"]}</span></figcaption></figure>'
        for n, d in DESTINOS.items())
    st.markdown(f'<div class="rumbo-galeria">{figuras}</div>', unsafe_allow_html=True)


# Formatos en español (fechas, miles con punto, coma decimal y nombres de rutas)
MESES_CORTOS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def fecha_es(fecha: str, con_anio: bool = True) -> str:
    """'2026-03-31' -> '31 mar 2026'."""
    f = pd.Timestamp(fecha)
    return f"{f.day} {MESES_CORTOS[f.month - 1]}" + (f" {f.year}" if con_anio else "")


def miles(x: float) -> str:
    """Entero con punto de miles: 37552 -> '37.552'."""
    return f"{x:,.0f}".replace(",", ".")


def decimal(x: float, d: int = 1) -> str:
    """Número con coma decimal: 45.6 -> '45,6'."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def nombre_ruta(texto: str) -> str:
    """'BOGOTÁ, D.C. → SANTIAGO DE CALI' -> 'Bogotá, D.C. → Santiago de Cali'."""
    menores = {"de", "del", "la", "las", "los", "y", "el"}
    palabras = []
    for i, w in enumerate(str(texto).replace("->", "→").split(" ")):
        if "." in w or w == "→":
            palabras.append(w.upper())
        elif i > 0 and w.lower() in menores:
            palabras.append(w.lower())
        else:
            palabras.append(w.capitalize())
    return " ".join(palabras)


# Íconos de un solo color: toman el color del texto (currentColor), sin emojis de colores.
ICONOS = {
    "repetir": '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10'
               ' 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg>',
}

