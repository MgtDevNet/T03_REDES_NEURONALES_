"""Módulo 1: pronóstico de demanda y planeación de la operación.

Integra `modulo1_demanda/src/predict.py` (inferencia PyTorch en vivo con la GRU guardada) con
`modulo1_demanda/src/flota.py` y `modulo1_demanda/configs/operacion.yaml`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # carpeta app/, para importar utils

from utils.estilo import configurar_pagina, creditos, decimal, fecha_es, miles, nombre_ruta, portada
from utils.modulos import cargar_modulo, estado_modulo

configurar_pagina("Demanda y operación")
portada(
    "Demanda y operación",
    "Pronóstico probabilístico de pasajeros a 30 días y dimensionamiento de flota, conductores y costos.",
    "terminal",
)

listo, mensaje = estado_modulo(1)
if not listo:
    st.info(f"Este módulo está en construcción. {mensaje}", icon=":material/construction:")
    creditos(["terminal"])
    st.stop()

mod1 = cargar_modulo(1)
from modulo1_demanda.src.flota import (
    cargar_config_yaml,
    dimensionar,
    dimensionar_corredor,
    estimar_tiempo_ciclo_horas,
)

cfg_op = cargar_config_yaml()
rutas_df = mod1.cargar_rutas()
ventanas = mod1.ventanas_disponibles()

# Estilos propios de esta página (encabezado de la ruta, etiquetas y cifras)
st.markdown(
    """<style>
    .m1-ruta {margin: .4rem 0 .2rem 0; font-size: 1.55rem; font-weight: 700; color: #0f3d4a; line-height: 1.2;}
    .m1-chips {margin: .3rem 0 .8rem 0;}
    .m1-chip {display: inline-block; font-size: .84rem; padding: 3px 12px; border-radius: 999px;
              margin: 0 .35rem .35rem 0; background: #eef7f5; color: #0e7490; border: 1px solid #cfe7e2;}
    .m1-chip b {color: #0f3d4a; font-weight: 600;}
    .m1-cifras .rumbo-cifra b {font-size: 1.6rem;}
    .m1-cifras .rumbo-cifra span {display: block; white-space: nowrap;}
    .m1-cifras .rumbo-cifra small {display: block; font-size: .8rem; color: #6b7a80; margin-top: .15rem;}
    </style>""",
    unsafe_allow_html=True,
)

NIVELES = {
    "p50": "P50 · mediana",
    "p75": "P75 · moderado",
    "p90": "P90 · recomendado",
    "p95": "P95 · conservador",
}
# Nombres cortos de los periodos (el detalle completo va en la ayuda del selector)
PERIODOS = {
    "F1_Abr2026_Futuro": "Futuro · 31 mar – 29 abr 2026",
    "W3_Mar2026_Reciente": "Marzo 2026 · operación reciente",
    "W2_Nov2025_Puentes": "Oct–nov 2025 · puentes festivos",
    "W1_Oct2025_Receso": "Octubre 2025 · receso escolar",
}

# Controles arriba, a lo ancho de la página
with st.container(border=True, key="caja_controles"):
    st.markdown("**Ruta y periodo**")
    c_ruta, c_ventana, c_nivel = st.columns([2.2, 1.9, 1.3])
    opciones_ruta = rutas_df["ruta_id"].tolist()
    etiquetas_ruta = {
        r.ruta_id: f"{nombre_ruta(r.ruta_nombre)} · {r.dist_linea_recta_km:.0f} km"
        for r in rutas_df.itertuples(index=False)
    }
    default_idx = opciones_ruta.index("11001_76001") if "11001_76001" in opciones_ruta else 0
    with c_ruta:
        ruta_id = st.selectbox(
            "Ruta intermunicipal",
            options=opciones_ruta,
            index=default_idx,
            format_func=lambda rid: etiquetas_ruta[rid],
        )
    ventanas_ruta = (
        mod1.ventanas_disponibles_para_ruta(ruta_id)
        if hasattr(mod1, "ventanas_disponibles_para_ruta")
        else ventanas
    )
    opciones_ventana = list(ventanas_ruta.keys()) if ventanas_ruta else list(ventanas.keys())
    with c_ventana:
        ventana_id = st.selectbox(
            "Periodo a pronosticar (30 días)",
            options=opciones_ventana,
            format_func=lambda w: PERIODOS.get(w, ventanas[w][1]),
            help="El periodo futuro aún no tiene datos reales; los otros tres son las ventanas de prueba del "
            "modelo y permiten comparar el pronóstico con lo que pasó.",
        )
    fecha_inicio = ventanas[ventana_id][0]
    with c_nivel:
        cuantil = st.selectbox(
            "Nivel de planeación (cuantil)",
            options=list(NIVELES),
            index=2,
            format_func=NIVELES.get,
            help="P50 es la mediana; P75, P90 y P95 cubren más demanda (P90: solo se supera 1 de cada 10 días), "
            "con más buses y más costo.",
        )

    st.markdown("**Operación**")
    ruta_info = rutas_df[rutas_df["ruta_id"] == ruta_id].iloc[0]
    ciclo_est = estimar_tiempo_ciclo_horas(float(ruta_info["dist_linea_recta_km"]))
    clases_veh = list(cfg_op["vehiculos"].keys())
    c_ocu, c_veh, c_ciclo, c_reg = st.columns([1.5, 1.9, 1.3, 1.0], vertical_alignment="bottom")
    with c_ocu:
        ocupacion_pct = st.slider(
            "Ocupación objetivo (%)",
            min_value=50,
            max_value=100,
            value=int(round(cfg_op["operacion"]["ocupacion_objetivo"] * 100)),
            step=5,
        )
    with c_veh:
        clase_veh = st.selectbox(
            "Clase de vehículo",
            options=clases_veh,
            index=clases_veh.index(cfg_op["operacion"].get("clase_vehiculo_default", "BUS")),
            format_func=lambda c: (
                f"{c} ({cfg_op['vehiculos'][c]['capacidad_sillas']} sillas · "
                f"${miles(cfg_op['vehiculos'][c]['costo_fijo_dia_cop'])} COP/día)"
            ),
        )
    with c_ciclo:
        tiempo_ciclo = st.number_input(
            "Ciclo ida y vuelta (horas)",
            min_value=1.0,
            max_value=72.0,
            value=float(ciclo_est),
            step=0.5,
            format="%.1f",
        )
    with c_reg:
        coordinar_regreso = st.checkbox(
            "Ida y regreso",
            value=bool(ruta_info["tiene_regreso"]),
            disabled=not bool(ruta_info["tiene_regreso"]),
            help="Dimensiona la flota con la demanda de los dos sentidos del corredor (si existe la ruta de regreso).",
        )

# Obtener pronóstico en vivo
try:
    pron_df = mod1.predecir(ruta_id=ruta_id, fecha_inicio=fecha_inicio, horizonte=30)
except ValueError as exc:
    st.warning(
        f"No es posible generar pronóstico para la ruta `{ruta_id}` en la ventana seleccionada "
        f"({ventanas[ventana_id][1]}): {exc}"
    )
    creditos(["terminal"])
    st.stop()

modelo_usado = str(pron_df["modelo"].iloc[0])
info_modelo = mod1.info_modelo_activo() if hasattr(mod1, "info_modelo_activo") else None

params_op = {
    "clase_vehiculo": clase_veh,
    "ocupacion_objetivo": ocupacion_pct / 100.0,
    "tiempo_ciclo_horas": float(tiempo_ciclo),
}

# Helper para dimensionar flota de cualquier tabla de pronóstico
def _calcular_flota(df_pron: pd.DataFrame, f_ini_str: str) -> tuple[pd.DataFrame, bool]:
    ruta_inv = f"{ruta_info['divipola_destino']}_{ruta_info['divipola_origen']}"
    if coordinar_regreso and bool(ruta_info["tiene_regreso"]) and ruta_inv in set(rutas_df["ruta_id"]):
        try:
            pron_rev = mod1.predecir(ruta_id=ruta_inv, fecha_inicio=f_ini_str, horizonte=len(df_pron))
            if len(pron_rev) == len(df_pron):
                fdf = dimensionar_corredor(df_pron[cuantil], pron_rev[cuantil], params=params_op)
                fdf["despachos"] = fdf["despachos_ciclo"]
                return fdf, True
        except ValueError:
            pass
    return dimensionar(df_pron[cuantil], params=params_op), False


flota_df, modo_corredor = _calcular_flota(pron_df, fecha_inicio)

# Pronóstico de los 30 días anteriores frente a lo real (fuera de muestra: nunca son días de entrenamiento)
fecha_prev_str = (pd.Timestamp(fecha_inicio) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
ajuste_df = pd.DataFrame()
flota_ajuste_df = pd.DataFrame()
try:
    cand_aj = mod1.predecir(ruta_id=ruta_id, fecha_inicio=fecha_prev_str, horizonte=30)
    if cand_aj["real"].notna().any():
        ajuste_df = cand_aj
        flota_ajuste_df, _ = _calcular_flota(ajuste_df, fecha_prev_str)
except ValueError:
    pass

# Partición del modelo a la que pertenecen los 30 días anteriores (ver tabla de particiones del informe)
PARTICION_PREVIA = {
    "2025-09-01": "validación (ago–sep 2025)",
    "2025-10-01": "prueba W1 (oct 2025)",
    "2026-03-01": "prueba W3 (mar 2026)",
}
particion_prev = PARTICION_PREVIA.get(fecha_prev_str, "fuera del entrenamiento")

# Encabezado de la ruta: nombre grande y etiquetas cortas
if modelo_usado.startswith("GRU_Global"):
    semilla = info_modelo["semillas"][0] if info_modelo and info_modelo.get("semillas") else None
    etiqueta_modelo = f"GRU (semilla {semilla})" if semilla is not None and semilla >= 0 else "GRU"
else:
    etiqueta_modelo = "GLM Poisson (respaldo)"
chips = [
    ("Distancia", f"{decimal(float(ruta_info['dist_linea_recta_km']))} km en línea recta"),
    ("Código", ruta_id),
    ("Flota", "corredor ida + regreso" if modo_corredor else "solo ida (ciclo simétrico)"),
    ("Modelo", etiqueta_modelo),
    ("Periodo", f"{fecha_es(pron_df['fecha'].iloc[0])} – {fecha_es(pron_df['fecha'].iloc[-1])}"),
]
st.markdown(
    f'<div class="m1-ruta">{nombre_ruta(ruta_info["ruta_nombre"])}</div><div class="m1-chips">'
    + "".join(f'<span class="m1-chip">{k}: <b>{v}</b></span>' for k, v in chips)
    + "</div>",
    unsafe_allow_html=True,
)
if info_modelo and not info_modelo.get("es_ensamble", False) and modelo_usado.startswith("GRU_Global"):
    st.caption(
        "La página corre en vivo `gru_global.pt`, la mejor semilla en validación (semilla 61, MAE = 55,92); "
        "el informe reporta el ensamble de 30 semillas (MAE = 51,41)."
    )

es_futuro = not pron_df["real"].notna().any()
if es_futuro:
    st.info(
        f"**Pronóstico a futuro, del {fecha_es(pron_df['fecha'].iloc[0])} al {fecha_es(pron_df['fecha'].iloc[-1])}.** "
        f"Todavía no hay datos reales para comparar: la GRU parte de los 56 días anteriores "
        f"(hasta el {fecha_es(str(pd.Timestamp(pron_df['fecha'].iloc[0]) - pd.Timedelta(days=1)))}) y del calendario.",
        icon=":material/event_upcoming:",
    )

# Cifras clave en tarjetas (no se cortan: bajan de línea si no caben)
idx_pico = int(pron_df[cuantil].idxmax())
cifras = [
    (miles(pron_df[cuantil].sum()), "pasajeros en 30 días",
     f"{cuantil.upper()} · ≈ {miles(pron_df[cuantil].mean())} por día"),
    (miles(pron_df.loc[idx_pico, cuantil]), "pasajeros el día pico", fecha_es(pron_df.loc[idx_pico, "fecha"])),
    (decimal(flota_df["vehiculos"].mean()), "buses por día", f"promedio · pico {int(flota_df['vehiculos'].max())}"),
    (decimal(flota_df["conductores"].mean()), "conductores por día",
     f"promedio · pico {int(flota_df['conductores'].max())}"),
    (f"${decimal(flota_df['costo_total_cop'].mean() / 1e6)} M", "costo por día (COP)", "buses + conductores"),
]
st.markdown(
    '<div class="rumbo-cifras m1-cifras">'
    + "".join(f'<div class="rumbo-cifra"><b>{v}</b><span>{t}</span><small>{d}</small></div>' for v, t, d in cifras)
    + "</div>",
    unsafe_allow_html=True,
)

# Gráficos interactivos con Plotly
col_g1, col_g2 = st.container(), st.container()  # uno debajo del otro, a todo el ancho
fechas_dt = pd.to_datetime(pron_df["fecha"])

with col_g1:
    st.subheader(f"30 días anteriores frente a lo real y pronóstico a 30 días — {cuantil.upper()}")
    fig = go.Figure()

    # 1) Bloque izquierdo: 30 días anteriores (real + pronóstico con intervalos de predicción del 80 % y 90 %)
    if not ajuste_df.empty:
        fechas_aj = pd.to_datetime(ajuste_df["fecha"])
        # Intervalo de predicción del 90 % (gris azulado suave)
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p95"], mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p05"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(100, 116, 139, 0.14)",
            name="Intervalo 90 % anteriores [P05–P95]", hoverinfo="skip",
        ))
        # Intervalo de predicción del 80 %
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p90"], mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p10"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(100, 116, 139, 0.24)",
            name="Intervalo 80 % anteriores [P10–P90]", hoverinfo="skip",
        ))
        # P50 de los 30 días anteriores
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p50"], mode="lines",
            name="P50 anteriores (30 d)",
            line=dict(color="#475569", width=1.9, dash="dot"),
            hovertemplate="%{y:,.0f} pax<extra>P50 anteriores</extra>",
        ))
        # Real observado en los 30 días anteriores
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["real"], mode="lines+markers",
            name="Real observado (30 d)",
            line=dict(color="#dc2626", width=2.0),
            marker=dict(size=4.5, color="#dc2626"),
            hovertemplate="%{y:,.0f} pax<extra>Real</extra>",
        ))
    else:
        hist_df = (
            mod1.obtener_historia_reciente(ruta_id=ruta_id, fecha_inicio=fecha_inicio, dias=30)
            if hasattr(mod1, "obtener_historia_reciente")
            else pd.DataFrame()
        )
        if not hist_df.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(hist_df["fecha"]),
                y=hist_df["pasajeros_origen"],
                mode="lines+markers",
                name="Real observado (30 d)",
                line=dict(color="#dc2626", width=1.9),
                marker=dict(size=4.5, color="#dc2626"),
                hovertemplate="%{y:,.0f} pax<extra>Real</extra>",
            ))

    # 2) Bloque derecho: 30 días siguientes (pronóstico) con intervalos de predicción del 80 % y 90 %
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p95"], mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p05"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(56, 189, 248, 0.16)",
        name="Intervalo 90 % pronóstico [P05–P95]", hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p90"], mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p10"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(56, 189, 248, 0.30)",
        name="Intervalo 80 % pronóstico [P10–P90]", hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p50"], mode="lines",
        name="P50 pronóstico",
        line=dict(color="#0284c7", width=2.4),
        hovertemplate="%{y:,.0f} pax<extra>P50 pronóstico</extra>",
    ))

    if cuantil != "p50":
        fig.add_trace(go.Scatter(
            x=fechas_dt, y=pron_df[cuantil], mode="lines+markers",
            name=f"Cuantil activo ({cuantil.upper()})",
            line=dict(color="#f59e0b", width=2.4, dash="dash"),
            marker=dict(size=4.5, color="#f59e0b"),
            hovertemplate=f"%{{y:,.0f}} pax<extra>{cuantil.upper()}</extra>",
        ))

    if not es_futuro:
        fig.add_trace(go.Scatter(
            x=fechas_dt, y=pron_df["real"], mode="lines+markers",
            name="Real (ventana evaluada)",
            line=dict(color="#b91c1c", width=1.8),
            marker=dict(size=4.5, color="#b91c1c"),
            hovertemplate="%{y:,.0f} pax<extra>Real</extra>",
        ))

    # Línea vertical separando los 30 días anteriores del pronóstico (30 d)
    fig.add_vline(x=fechas_dt.iloc[0], line_width=1.5, line_dash="dot", line_color="#334155")
    fig.add_annotation(
        x=fechas_dt.iloc[0], y=1.03, yref="paper",
        text="Inicio pronóstico (30 d siguientes)", showarrow=False,
        font=dict(size=10.5, color="#334155"),
        xanchor="left", xshift=5,
    )

    fig.update_layout(
        height=450,
        margin=dict(l=12, r=12, t=30, b=95),
        hovermode="x unified",
        yaxis_title="Pasajeros / día",
        xaxis_title=None,
        xaxis=dict(tickformat="%d/%m", hoverformat="%d/%m/%Y"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        ),
        template="plotly_white",
        separators=",.",
    )
    st.plotly_chart(fig, width="stretch")

with col_g2:
    st.subheader(f"Flota y conductores requeridos por día — {cuantil.upper()}")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=fechas_dt,
        y=flota_df["vehiculos"],
        name="Buses",
        marker_color="#22c55e",
        customdata=flota_df[["despachos", "costo_total_cop"]].to_numpy(),
        hovertemplate="<b>%{y:d} buses</b> · %{customdata[0]:d} despachos<br>Costo total: $%{customdata[1]:,.0f} COP<extra>Buses</extra>",
    ))
    fig2.add_trace(go.Bar(
        x=fechas_dt,
        y=flota_df["conductores"],
        name="Conductores",
        marker_color="#8b5cf6",
        hovertemplate="<b>%{y:d} conductores</b><extra>Conductores</extra>",
    ))
    fig2.update_layout(
        barmode="group",
        height=380,
        margin=dict(l=12, r=12, t=30, b=95),
        hovermode="x unified",
        yaxis_title="Unidades / personas",
        xaxis_title=None,
        xaxis=dict(tickformat="%d/%m", hoverformat="%d/%m/%Y"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        ),
        template="plotly_white",
        separators=",.",
    )
    st.plotly_chart(fig2, width="stretch")

# Dos tablas debajo: (1) pronóstico de los 30 días siguientes y (2) pronóstico de los 30 días anteriores frente a lo real
st.subheader("Tablas de resultados diarios y descarga CSV")

NOMBRES_COLUMNAS = {
    "fecha": "Fecha", "real": "Real", "p05": "P05", "p10": "P10", "p50": "P50", "p75": "P75", "p90": "P90",
    "p95": "P95", "despachos": "Despachos", "vehiculos": "Buses", "conductores": "Conductores",
    "vueltas_dia": "Vueltas por día", "costo_total_cop": "Costo (COP)", "error_abs_p50": "Error P50",
    "en_intervalo_90": "Dentro del intervalo 90 %",
}


def mostrar_tabla(df: pd.DataFrame) -> None:
    """Muestra la tabla con nombres en español y cifras redondeadas (sin tocar el CSV descargable)."""
    vista = df.copy()
    enteros = [c for c in ("real", "p05", "p10", "p50", "p75", "p90", "p95", "error_abs_p50") if c in vista]
    vista[enteros] = vista[enteros].round(0)
    vista = vista.rename(columns=NOMBRES_COLUMNAS)
    config = {c: st.column_config.NumberColumn(format="localized") for c in vista.columns
              if c not in ("Fecha", "Dentro del intervalo 90 %", "Vueltas por día")}
    config["Vueltas por día"] = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(vista, width="stretch", hide_index=True, column_config=config)
tab_pron, tab_ajuste = st.tabs([
    f"Pronóstico de los 30 días siguientes ({pron_df['fecha'].iloc[0]} a {pron_df['fecha'].iloc[-1]})",
    (
        f"30 días anteriores frente a lo real ({ajuste_df['fecha'].iloc[0]} a {ajuste_df['fecha'].iloc[-1]})"
        if not ajuste_df.empty
        else "30 días anteriores frente a lo real (no disponible en esta ventana)"
    ),
])

cols_base_pron = ["fecha", "p05", "p50", cuantil, "p95"] + ([] if es_futuro else ["real"])
cols_base_pron = list(dict.fromkeys(cols_base_pron))
tabla_pron = pd.concat(
    [
        pron_df[cols_base_pron].reset_index(drop=True),
        flota_df[["despachos", "vehiculos", "conductores", "vueltas_dia", "costo_total_cop"]].reset_index(drop=True),
    ],
    axis=1,
)

with tab_pron:
    mostrar_tabla(tabla_pron)
    st.download_button(
        "Descargar pronóstico de los 30 días siguientes (CSV)",
        data=tabla_pron.to_csv(index=False).encode("utf-8"),
        file_name=f"pronostico_30d_siguientes_{ruta_id}_{ventana_id}_{cuantil}.csv",
        mime="text/csv",
    )

with tab_ajuste:
    if not ajuste_df.empty:
        cols_aj = list(dict.fromkeys(["fecha", "real", "p05", "p50", cuantil, "p95"]))
        tabla_aj = pd.concat(
            [
                ajuste_df[cols_aj].reset_index(drop=True),
                flota_ajuste_df[["despachos", "vehiculos", "conductores", "costo_total_cop"]].reset_index(drop=True),
            ],
            axis=1,
        )
        tabla_aj["error_abs_p50"] = (tabla_aj["real"] - tabla_aj["p50"]).abs().round(1)
        tabla_aj["en_intervalo_90"] = (tabla_aj["real"] >= tabla_aj["p05"]) & (tabla_aj["real"] <= tabla_aj["p95"])
        mae_aj = float(tabla_aj["error_abs_p50"].mean())
        cob_aj = float(tabla_aj["en_intervalo_90"].mean() * 100.0)
        st.caption(
            f"**Pronóstico de los 30 días anteriores frente a lo real** (fuera de muestra: días de {particion_prev}, "
            f"no usados para ajustar los pesos): MAE (P50) = **{mae_aj:,.1f} pax/día** · "
            f"Cobertura del intervalo de predicción del 90 % = **{cob_aj:.1f} %**"
        )
        mostrar_tabla(tabla_aj)
        st.download_button(
            "Descargar 30 días anteriores frente a lo real (CSV)",
            data=tabla_aj.to_csv(index=False).encode("utf-8"),
            file_name=f"pronostico_30d_anteriores_vs_real_{ruta_id}_{fecha_prev_str}_{cuantil}.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "Para esta ventana no hay 56 días históricos continuos antes de los 30 días anteriores "
            "(corte estructural de diciembre de 2025). Selecciona el pronóstico futuro (`31 mar – 29 abr 2026`) o las "
            "ventanas de octubre/noviembre 2025 para ver ambas tablas."
        )

st.caption(
    "Parámetros operativos cargados desde `modulo1_demanda/configs/operacion.yaml` "
    "(jornada ordinaria CST Art. 161 / Ley 2101 de 2021 y Ley 2466 de 2025 Art. 11; conducción efectiva PESV Res. 40595 de 2022)."
)
creditos(["terminal"])
