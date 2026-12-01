"""Módulo 1: pronóstico de demanda y planeación de la operación.

Integra `modulo1_demanda/src/predict.py` (inferencia PyTorch en vivo con la GRU guardada) con
`modulo1_demanda/src/flota.py` y `modulo1_demanda/configs/operacion.yaml`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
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
        "Ventana de evaluación (30 días)",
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

# Dimensionar flota (individual o coordinada ida/regreso)
ruta_inversa_id = f"{ruta_info['divipola_destino']}_{ruta_info['divipola_origen']}"
modo_corredor = False
if coordinar_regreso and bool(ruta_info["tiene_regreso"]) and ruta_inversa_id in set(rutas_df["ruta_id"]):
    try:
        pron_rev = mod1.predecir(ruta_id=ruta_inversa_id, fecha_inicio=fecha_inicio, horizonte=len(pron_df))
        if len(pron_rev) == len(pron_df):
            flota_df = dimensionar_corredor(pron_df[cuantil], pron_rev[cuantil], params=params_op)
            flota_df["despachos"] = flota_df["despachos_ciclo"]
            modo_corredor = True
        else:
            flota_df = dimensionar(pron_df[cuantil], params=params_op)
    except ValueError:
        flota_df = dimensionar(pron_df[cuantil], params=params_op)
else:
    flota_df = dimensionar(pron_df[cuantil], params=params_op)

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

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"Demanda 30d ({cuantil.upper()})", f"{pron_df[cuantil].sum():,.0f} pax", f"Prom: {pron_df[cuantil].mean():,.0f}/día")
idx_pico = int(pron_df[cuantil].idxmax())
k2.metric("Día pico", f"{pron_df.loc[idx_pico, cuantil]:,.0f} pax", str(pron_df.loc[idx_pico, "fecha"]))
k3.metric("Buses / día", f"{flota_df['vehiculos'].mean():.1f}", f"Pico: {int(flota_df['vehiculos'].max())} buses")
k4.metric("Conductores / día", f"{flota_df['conductores'].mean():.1f}", f"Pico: {int(flota_df['conductores'].max())} cond.")
k5.metric("Costo est. / día", f"${flota_df['costo_total_cop'].mean() / 1e6:.2f} M", "COP (buses + cond.)")

# Gráficos
col_g1, col_g2 = st.columns([1.35, 1.0])
fechas_dt = pd.to_datetime(pron_df["fecha"])

with col_g1:
    st.subheader(f"Pronóstico a 30 días — {cuantil.upper()} y bandas de incertidumbre")
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.fill_between(fechas_dt, pron_df["p05"], pron_df["p95"], color="#38bdf8", alpha=0.18, label="IC 90% [P05–P95]")
    ax.fill_between(fechas_dt, pron_df["p10"], pron_df["p90"], color="#38bdf8", alpha=0.30, label="IC 80% [P10–P90]")
    ax.plot(fechas_dt, pron_df["p50"], color="#0284c7", lw=2.0, label="P50 (mediana)")
    if cuantil != "p50":
        ax.plot(fechas_dt, pron_df[cuantil], color="#f59e0b", lw=2.0, ls="--", label=f"Cuantil activo ({cuantil.upper()})")
    if pron_df["real"].notna().any():
        ax.plot(fechas_dt, pron_df["real"], color="#dc2626", lw=1.6, marker="o", ms=3.2, label="Real observado")
    ax.set_ylabel("Pasajeros / día")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with col_g2:
    st.subheader("Flota y conductores requeridos por día")
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.0))
    x = range(len(fechas_dt))
    ax2.bar([i - 0.18 for i in x], flota_df["vehiculos"], width=0.36, color="#22c55e", label="Buses")
    ax2.bar([i + 0.18 for i in x], flota_df["conductores"], width=0.36, color="#8b5cf6", label="Conductores")
    step = max(1, len(fechas_dt) // 6)
    ax2.set_xticks(list(x)[::step])
    ax2.set_xticklabels([d.strftime("%m-%d") for d in fechas_dt][::step], fontsize=8)
    ax2.set_ylabel("Unidades / personas")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)
    fig2.tight_layout()
    st.pyplot(fig2, width="stretch")
    plt.close(fig2)

# Tabla descargable
tabla = pd.concat(
    [
        pron_df[["fecha", "p05", "p50", cuantil, "p95", "real"]].loc[:, ~pd.Index(["fecha", "p05", "p50", cuantil, "p95", "real"]).duplicated()],
        flota_df[["despachos", "vehiculos", "conductores", "vueltas_dia", "costo_total_cop"]].reset_index(drop=True),
    ],
    axis=1,
)
with st.expander("Ver programación operativa diaria y descargar CSV", expanded=False):
    st.dataframe(tabla, width="stretch", hide_index=True)
    st.download_button(
        "Descargar programación en CSV",
        data=tabla.to_csv(index=False).encode("utf-8"),
        file_name=f"programacion_{ruta_id}_{ventana_id}_{cuantil}.csv",
        mime="text/csv",
    )

st.caption(
    "Parámetros operativos cargados desde `modulo1_demanda/configs/operacion.yaml` "
    "(jornada ordinaria CST Art. 161 / Ley 2101 de 2021 y Ley 2466 de 2025 Art. 11; conducción efectiva PESV Res. 40595 de 2022)."
)
creditos(["terminal"])
