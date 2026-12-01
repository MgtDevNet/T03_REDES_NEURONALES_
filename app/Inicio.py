"""Punto de entrada de TravesIA, la app del Trabajo 3: arma el menú de páginas.

Levantar localmente, desde la raíz del repositorio:
    streamlit run app/Inicio.py

El menú usa los títulos reales de cada página (con tildes) e íconos de un solo color. Las direcciones
(url_path) se mantienen como antes, así que los enlaces existentes siguen funcionando.
"""

import streamlit as st

paginas = [
    st.Page("pagina_inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page("pages/1_Demanda_y_operacion.py", title="Demanda y operación", icon=":material/directions_bus:",
            url_path="Demanda_y_operacion"),
    st.Page("pages/2_Conduccion_distractiva.py", title="Conducción segura", icon=":material/shield:",
            url_path="Conduccion_distractiva"),
    st.Page("pages/3_Recomendacion_de_destinos.py", title="Destinos para ti", icon=":material/travel_explore:",
            url_path="Recomendacion_de_destinos"),
]
st.navigation(paginas).run()
