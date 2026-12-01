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

from utils.estilo import configurar_pagina, creditos, portada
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

# Controles en barra lateral
with st.sidebar:
    st.subheader("1. Ruta y ventana")
    opciones_ruta = rutas_df["ruta_id"].tolist()
    etiquetas_ruta = {
        r.ruta_id: f"{r.ruta_nombre} ({r.dist_linea_recta_km:.0f} km · ~{r.media_pax_origen_dia:.0f} pax/d)"
        for r in rutas_df.itertuples(index=False)
    }
    default_idx = opciones_ruta.index("11001_76001") if "11001_76001" in opciones_ruta else 0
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
    ventana_id = st.selectbox(
        "Horizonte de pronóstico (30 días)",
        options=opciones_ventana,
        format_func=lambda w: ventanas[w][1],
    )
    fecha_inicio = ventanas[ventana_id][0]

    st.subheader("2. Parámetros operativos")
    cuantil = st.selectbox(
        "Cuantil de planeación (nivel de riesgo)",
        options=["p50", "p75", "p90", "p95"],
        index=2,
        format_func=lambda q: {
            "p50": "P50 — Pronóstico puntual (mediana)",
            "p75": "P75 — Riesgo moderado",
            "p90": "P90 — Alta cobertura (recomendado)",
            "p95": "P95 — Conservador (pico extremo)",
        }[q],
    )
    ocupacion_pct = st.slider(
        "Ocupación objetivo (%)",
        min_value=50,
        max_value=100,
        value=int(round(cfg_op["operacion"]["ocupacion_objetivo"] * 100)),
        step=5,
    )
    clases_veh = list(cfg_op["vehiculos"].keys())
    clase_veh = st.selectbox(
        "Clase de vehículo (operacion.yaml)",
        options=clases_veh,
        index=clases_veh.index(cfg_op["operacion"].get("clase_vehiculo_default", "BUS")),
        format_func=lambda c: (
            f"{c} ({cfg_op['vehiculos'][c]['capacidad_sillas']} sillas · "
            f"${cfg_op['vehiculos'][c]['costo_fijo_dia_cop']:,.0f} COP/d)"
        ),
    )

    ruta_info = rutas_df[rutas_df["ruta_id"] == ruta_id].iloc[0]
    ciclo_est = estimar_tiempo_ciclo_horas(float(ruta_info["dist_linea_recta_km"]))
    tiempo_ciclo = st.number_input(
        "Tiempo de ciclo ida y vuelta (horas)",
        min_value=1.0,
        max_value=72.0,
        value=float(ciclo_est),
        step=0.5,
    )
    coordinar_regreso = st.checkbox(
        "Coordinar par Ida + Regreso (si existe)",
        value=bool(ruta_info["tiene_regreso"]),
        disabled=not bool(ruta_info["tiene_regreso"]),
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

# Ajuste de los 30 días previos (dentro de muestra, con reales e intervalos de confianza)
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

# Encabezado de ruta y KPIs
nota_modelo = ""
if info_modelo and not info_modelo.get("es_ensamble", False) and modelo_usado.startswith("GRU_Global"):
    nota_modelo = (
        " · *Inferencia en vivo con `gru_global.pt` (mejor semilla en validación, semilla 61, MAE = 55.92; "
        "el informe reporta el ensamble de 30 semillas, MAE = 51.41).*"
    )
st.caption(
    f"**Ruta:** {ruta_info['ruta_nombre']} (`{ruta_id}`) · **Distancia:** {ruta_info['dist_linea_recta_km']:.1f} km · "
    f"**Modelo activo:** `{modelo_usado}` · **Modo flota:** "
    f"{'Corredor Ida + Regreso' if modo_corredor else 'Unidireccional (ciclo simétrico)'}{nota_modelo}"
)

es_futuro = not pron_df["real"].notna().any()
if es_futuro:
    st.info(
        f"**Pronóstico prospectivo fuera de muestra** (`{pron_df['fecha'].iloc[0]}` a `{pron_df['fecha'].iloc[-1]}`): "
        "proyección en vivo con la GRU a partir de los 56 días históricos previos hasta el 2026-03-30 y el calendario futuro "
        "(sin observaciones reales aún)."
    )

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"Demanda 30d ({cuantil.upper()})", f"{pron_df[cuantil].sum():,.0f} pax", f"Prom: {pron_df[cuantil].mean():,.0f}/día")
idx_pico = int(pron_df[cuantil].idxmax())
k2.metric("Día pico", f"{pron_df.loc[idx_pico, cuantil]:,.0f} pax", str(pron_df.loc[idx_pico, "fecha"]))
k3.metric("Buses / día", f"{flota_df['vehiculos'].mean():.1f}", f"Pico: {int(flota_df['vehiculos'].max())} buses")
k4.metric("Conductores / día", f"{flota_df['conductores'].mean():.1f}", f"Pico: {int(flota_df['conductores'].max())} cond.")
k5.metric("Costo est. / día", f"${flota_df['costo_total_cop'].mean() / 1e6:.2f} M", "COP (buses + cond.)")

# Gráficos interactivos con Plotly
col_g1, col_g2 = st.columns([1.4, 1.0])
fechas_dt = pd.to_datetime(pron_df["fecha"])

with col_g1:
    st.subheader(f"Serie histórica (30 d ajuste) y pronóstico a 30 días — {cuantil.upper()}")
    fig = go.Figure()

    # 1) Bloque izquierdo: últimos 30 días reales + ajuste con bandas IC 80% / IC 90%
    if not ajuste_df.empty:
        fechas_aj = pd.to_datetime(ajuste_df["fecha"])
        # Banda IC 90% del ajuste (gris-azulado suave)
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p95"], mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p05"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(100, 116, 139, 0.14)",
            name="IC 90% ajuste [P05–P95]", hoverinfo="skip",
        ))
        # Banda IC 80% del ajuste
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p90"], mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p10"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(100, 116, 139, 0.24)",
            name="IC 80% ajuste [P10–P90]", hoverinfo="skip",
        ))
        # P50 del ajuste
        fig.add_trace(go.Scatter(
            x=fechas_aj, y=ajuste_df["p50"], mode="lines",
            name="P50 ajuste (30 d)",
            line=dict(color="#475569", width=1.9, dash="dot"),
            hovertemplate="%{y:,.0f} pax<extra>P50 ajuste</extra>",
        ))
        # Real observado en los 30 días de ajuste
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

    # 2) Bloque derecho: 30 días siguientes (pronóstico) con bandas IC 80% / IC 90%
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p95"], mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p05"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(56, 189, 248, 0.16)",
        name="IC 90% pronóstico [P05–P95]", hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p90"], mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fechas_dt, y=pron_df["p10"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(56, 189, 248, 0.30)",
        name="IC 80% pronóstico [P10–P90]", hoverinfo="skip",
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

    # Línea vertical separando ajuste (30 d) vs pronóstico (30 d)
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
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        ),
        template="plotly_white",
    )
    st.plotly_chart(fig, width="stretch")

with col_g2:
    st.subheader("Flota y conductores requeridos por día")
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
        height=450,
        margin=dict(l=12, r=12, t=30, b=95),
        hovermode="x unified",
        yaxis_title="Unidades / personas",
        xaxis_title=None,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        ),
        template="plotly_white",
    )
    st.plotly_chart(fig2, width="stretch")

# Dos tablas debajo: (1) Ajuste dentro de la muestra (30 d previos) y (2) Predicciones fuera de la muestra (30 d siguientes)
st.subheader("Tablas de resultados diarios y descarga CSV")
tab_pron, tab_ajuste = st.tabs([
    f"Predicciones fuera de muestra ({pron_df['fecha'].iloc[0]} a {pron_df['fecha'].iloc[-1]})",
    (
        f"Ajuste dentro de muestra ({ajuste_df['fecha'].iloc[0]} a {ajuste_df['fecha'].iloc[-1]})"
        if not ajuste_df.empty
        else "Ajuste dentro de muestra (no disponible en esta ventana)"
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
    st.dataframe(tabla_pron, width="stretch", hide_index=True)
    st.download_button(
        "Descargar predicciones fuera de muestra (CSV)",
        data=tabla_pron.to_csv(index=False).encode("utf-8"),
        file_name=f"predicciones_fuera_muestra_{ruta_id}_{ventana_id}_{cuantil}.csv",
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
        tabla_aj["en_ic90"] = (tabla_aj["real"] >= tabla_aj["p05"]) & (tabla_aj["real"] <= tabla_aj["p95"])
        mae_aj = float(tabla_aj["error_abs_p50"].mean())
        cob_aj = float(tabla_aj["en_ic90"].mean() * 100.0)
        st.caption(
            f"**Resumen del ajuste (últimos 30 días observados):** "
            f"MAE (P50) = **{mae_aj:,.1f} pax/día** · Cobertura IC 90 % = **{cob_aj:.1f} %**"
        )
        st.dataframe(tabla_aj, width="stretch", hide_index=True)
        st.download_button(
            "Descargar ajuste dentro de muestra (CSV)",
            data=tabla_aj.to_csv(index=False).encode("utf-8"),
            file_name=f"ajuste_dentro_muestra_{ruta_id}_{fecha_prev_str}_{cuantil}.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "Para esta ventana de evaluación no hay 56 días históricos continuos previos al bloque de ajuste de 30 días "
            "(corte estructural de diciembre de 2025). Selecciona el pronóstico futuro (`31 mar – 29 abr 2026`) o las "
            "ventanas de octubre/noviembre 2025 para ver ambas tablas."
        )

st.caption(
    "Parámetros operativos cargados desde `modulo1_demanda/configs/operacion.yaml` "
    "(jornada ordinaria CST Art. 161 / Ley 2101 de 2021 y Ley 2466 de 2025 Art. 11; conducción efectiva PESV Res. 40595 de 2022)."
)
creditos(["terminal"])
