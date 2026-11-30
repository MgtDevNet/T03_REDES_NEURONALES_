"""Análisis cuantitativo reproducible de las 4 preguntas de negocio y figura de arquitectura GRU.

Ejecución desde la raíz del repositorio:
    python -m modulo1_demanda.src.preguntas_negocio

Genera:
- results/preguntas_negocio/q1_q2_dimensionamiento_30d.csv
- results/preguntas_negocio/q1_sensibilidad_flota.csv
- results/preguntas_negocio/q3_valor_pronostico_gru_vs_glm.csv
- results/preguntas_negocio/q4_temporada_alta_vs_normal.csv
- figures/gru/arquitectura_gru.png
- figures/gru/negocio_01_flota_conductores_30d.png
- figures/gru/negocio_02_sensibilidad_flota.png
- figures/gru/negocio_03_valor_pronostico_cop.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .flota import cargar_config_yaml, dimensionar, estimar_tiempo_ciclo_horas

MODULE_DIR = Path(__file__).resolve().parents[1]
RUTAS_CSV = MODULE_DIR / "data" / "processed" / "rutas.csv"
CAL_CSV = MODULE_DIR / "data" / "processed" / "calendario_diario.csv"
GRU_ENS_CSV = MODULE_DIR / "results" / "gru" / "pronosticos_30d_gru_ensamble.csv"
DEEPAR_ENS_CSV = MODULE_DIR / "results" / "deepar_optimizado" / "pronosticos_ensamble_deepar_30_semillas.csv"
GLM_CSV = MODULE_DIR / "results" / "pronosticos_todas_ventanas.csv"
OUT_RES_DIR = MODULE_DIR / "results" / "preguntas_negocio"
OUT_FIG_DIR = MODULE_DIR / "figures" / "gru"


def generar_diagrama_arquitectura_gru(out_path: Path) -> None:
    """Dibuja la arquitectura ganadora GRUGlobalCuantiles (gru_h128_l1_d15_lr1e3, 134,038 params)."""
    fig, ax = plt.subplots(figsize=(13, 6.8), dpi=160)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#e0f2fe", ec="#0284c7", title_color="#0f172a"):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.7,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#1e293b")

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#334155", lw=1.5),
        )

    ax.text(
        6.5, 6.95,
        "Arquitectura Ganadora: GRU Global Encoder–Decoder con Covariables Futuras (gru_h128_l1_d15_lr1e3 · 134,038 params)",
        ha="center", va="top", fontsize=11.5, fontweight="bold", color="#0f172a",
    )

    # Entradas izquierda
    box(0.3, 4.9, 2.7, 1.45, "Historia X_hist", "[B, 56, 5]\npax_origen, pax_transito,\nflags ausencia/anomalía\n(log1p + std train-only)", fc="#f1f5f9", ec="#475569")
    box(0.3, 2.95, 2.7, 1.35, "Contexto Ruta", "ruta_id → Embedding(849→16)\n+ log1p(dist_km) [B, 1]\n→ Contexto [B, 17]", fc="#fef3c7", ec="#d97706")
    box(0.3, 0.75, 2.7, 1.65, "Calendario Futuro X_fut", "[B, 30, 12] (conocido ≥30d)\nsin/cos sem & año, fin_sem,\nfestivo, víspera, puente,\nSem. Santa, receso, temp.", fc="#dcfce7", ec="#16a34a")

    # Encoder
    box(3.8, 4.65, 2.8, 1.7, "Encoder GRU (1 capa)", "Input: [B, 56, 22]\n(X_hist ⊕ Contexto)\nhidden_size = 128\nActivación: tanh / σ\nParams: 58,368", fc="#dbeafe", ec="#2563eb")
    # Estado oculto
    box(4.25, 2.85, 1.9, 1.0, "Estado Oculto h_T", "[1, B, 128]\nResumen dinámico\nde la ruta", fc="#ede9fe", ec="#7c3aed")
    # Decoder
    box(3.8, 0.75, 2.8, 1.65, "Decoder GRU (1 capa)", "Input: [B, 30, 29]\n(X_fut ⊕ Contexto)\nInit: h_0 = h_T\nhidden_size = 128\nParams: 61,056", fc="#dbeafe", ec="#2563eb")

    # Cabeza de cuantiles
    box(7.4, 1.55, 2.45, 2.25, "Proyección + Regularización", "LayerNorm(128)\nDropout(p = 0.15)\nLinear(128 → 6)\nSalida bruta [B, 6, 30]\nParams: 1,030", fc="#fce7f3", ec="#db2777")
    box(10.35, 1.55, 2.35, 2.25, "Cuantiles Monótonos", "q₀ libre\nq_k = q_{k-1} + softplus(Δ_k)\n(sin cruce de cuantiles)\nSalida: [B, 6, 30]\nP05, P10, P50, P75, P90, P95", fc="#dcfce7", ec="#15803d")

    # Caja resumen entrenamiento
    box(7.4, 4.65, 5.3, 1.7, "Entrenamiento y Optimización (GPU CUDA)",
        "Pérdida: Pinball Loss sobre log1p estandarizado (train-only)\n"
        "Optimizador: AdamW (lr = 1e-3, wd = 1e-4, grad_clip = 1.0)\n"
        "Búsqueda: 8 configs en validación | Final: 30 semillas (42..71)\n"
        "Ensamble 30 sem.: MAE = 51.41 · MASE = 0.8037 · IC90 = 88.87%",
        fc="#f8fafc", ec="#0f172a")

    arrow(3.0, 5.6, 3.8, 5.6)
    arrow(3.0, 3.8, 3.8, 5.1)
    arrow(3.0, 3.4, 3.8, 1.9)
    arrow(3.0, 1.55, 3.8, 1.55)
    arrow(5.2, 4.65, 5.2, 3.85)
    arrow(5.2, 2.85, 5.2, 2.4)
    arrow(6.6, 1.65, 7.4, 2.4)
    arrow(9.85, 2.65, 10.35, 2.65)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def ejecutar_preguntas_negocio() -> dict:
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = cargar_config_yaml()
    rutas = pd.read_csv(RUTAS_CSV, dtype={"ruta_id": str})
    cal = pd.read_csv(CAL_CSV)
    gru = pd.read_csv(GRU_ENS_CSV, dtype={"ruta_id": str})
    glm = pd.read_csv(GLM_CSV, dtype={"ruta_id": str})
    dar = pd.read_csv(DEEPAR_ENS_CSV, dtype={"ruta_id": str}) if DEEPAR_ENS_CSV.exists() else None

    KEYS = ["ventana_test", "ruta_id", "fecha", "horizonte"]
    for df in (gru, glm) + ((dar,) if dar is not None else ()):
        df["fecha"] = pd.to_datetime(df["fecha"]).dt.strftime("%Y-%m-%d")
        df["horizonte"] = df["horizonte"].astype(int)

    # Interseccion pareada exacta GRU vs GLM vs DeepAR (58,590 obs., 808 rutas)
    merged = gru.merge(
        glm[KEYS + ["pred_naive", "p50", "p75", "p90", "p95"]],
        on=KEYS, how="inner", suffixes=("_gru", "_glm"),
    )
    if dar is not None:
        dar_sub = dar[KEYS + ["p50", "p75", "p90", "p95"]].rename(
            columns={"p50": "p50_dar", "p75": "p75_dar", "p90": "p90_dar", "p95": "p95_dar"}
        )
        merged = merged.merge(dar_sub, on=KEYS, how="inner")
    merged = merged.merge(rutas[["ruta_id", "ruta_nombre", "dist_linea_recta_km", "tiene_regreso", "par_id"]], on="ruta_id", how="left")
    merged = merged.merge(cal[["fecha", "es_festivo", "es_puente", "es_receso_octubre", "es_fin_semana"]], on="fecha", how="left")

    # Precalcular tiempo de ciclo y vueltas por ruta usando operacion.yaml (una sola lectura)
    sinu = float(cfg["operacion"]["factor_sinuosidad_vial"])
    vel = float(cfg["operacion"]["velocidad_comercial_kmh"])
    t_term = float(cfg["operacion"]["tiempo_terminal_horas"])
    ciclo_por_ruta = {
        str(r.ruta_id): estimar_tiempo_ciclo_horas(float(r.dist_linea_recta_km), sinu, vel, t_term)
        for r in rutas.itertuples(index=False)
    }
    merged["tiempo_ciclo_h"] = merged["ruta_id"].map(ciclo_por_ruta)
    cap_sillas = float(cfg["vehiculos"]["BUS"]["capacidad_sillas"])
    ocup_def = float(cfg["operacion"]["ocupacion_objetivo"])
    cap_ef = cap_sillas * ocup_def
    horas_op = float(cfg["operacion"]["horas_operacion_dia"])
    jornada = float(cfg["conductores"]["jornada_max_horas_dia"])
    dias_sem = float(cfg["conductores"]["dias_trabajo_semana"])
    ausent = float(cfg["conductores"]["factor_ausentismo"])
    turnos_bus = horas_op / jornada
    factor_reserva = (7.0 / dias_sem) * (1.0 + ausent)

    c_veh = float(cfg["vehiculos"]["BUS"]["costo_fijo_dia_cop"])
    c_cond = float(cfg["conductores"]["costo_conductor_dia_cop"])
    c_unmet = float(cfg["penalizaciones"]["costo_pasajero_no_atendido_cop"])
    c_idle = float(cfg["penalizaciones"]["costo_vehiculo_sobrante_dia_cop"])

    merged["vueltas_dia"] = horas_op / np.maximum(merged["tiempo_ciclo_h"], 0.25)

    # ------------------------------------------------------------------
    # Q1 & Q2: Dimensionamiento de flota y conductores (W3 o W1, GRU P90)
    # ------------------------------------------------------------------
    w_q1 = merged[merged["ventana_test"] == "W1_Oct2025_Receso"].copy()
    w_q1["desp_p90"] = np.ceil(w_q1["p90_gru"] / cap_ef).astype(int)
    w_q1["veh_p90"] = np.ceil(w_q1["desp_p90"] / w_q1["vueltas_dia"]).astype(int)
    w_q1["cond_p90"] = np.ceil(w_q1["veh_p90"] * turnos_bus * factor_reserva).astype(int)
    w_q1["costo_op_cop"] = w_q1["veh_p90"] * c_veh + w_q1["cond_p90"] * c_cond

    q1_diario = w_q1.groupby("fecha").agg(
        rutas=("ruta_id", "nunique"),
        demanda_p90=("p90_gru", "sum"),
        despachos=("desp_p90", "sum"),
        vehiculos=("veh_p90", "sum"),
        conductores=("cond_p90", "sum"),
        costo_op_mcop=("costo_op_cop", lambda s: s.sum() / 1e6),
    ).reset_index()

    # Calculo consolidado por corredor (par_id): en pares bidireccionales, despachos_ciclo = max(Ida, Regreso)
    w_q1_corr = (
        w_q1.groupby(["fecha", "par_id"], as_index=False)
        .agg(desp_ciclo=("desp_p90", "max"), vueltas_dia=("vueltas_dia", "first"))
    )
    w_q1_corr["veh_corr"] = np.ceil(w_q1_corr["desp_ciclo"] / w_q1_corr["vueltas_dia"]).astype(int)
    w_q1_corr["cond_corr"] = np.ceil(w_q1_corr["veh_corr"] * turnos_bus * factor_reserva).astype(int)
    q1_corr_diario = w_q1_corr.groupby("fecha", as_index=False).agg(
        vehiculos_corredor=("veh_corr", "sum"),
        conductores_corredor=("cond_corr", "sum"),
    )
    q1_diario = q1_diario.merge(q1_corr_diario, on="fecha", how="left")
    q1_diario.to_csv(OUT_RES_DIR / "q1_q2_dimensionamiento_30d.csv", index=False, encoding="utf-8")

    # Sensibilidad Q1: +/-10% demanda y +/-10% en cada parámetro operativo
    def total_veh_diario(dem_mult=1.0, ocup=ocup_def, sillas=cap_sillas, h_op=horas_op, ciclo_mult=1.0):
        desp = np.ceil((w_q1["p90_gru"] * dem_mult) / (sillas * ocup))
        vueltas = h_op / np.maximum(w_q1["tiempo_ciclo_h"] * ciclo_mult, 0.25)
        return float(np.ceil(desp / vueltas).sum() / 30.0)

    base_veh = total_veh_diario()
    sens_rows = [
        ("Demanda +10%", total_veh_diario(dem_mult=1.10)),
        ("Demanda -10%", total_veh_diario(dem_mult=0.90)),
        ("Ocupación objetivo -10% (72%)", total_veh_diario(ocup=ocup_def * 0.90)),
        ("Ocupación objetivo +10% (88%)", total_veh_diario(ocup=ocup_def * 1.10)),
        ("Tiempo de ciclo +10%", total_veh_diario(ciclo_mult=1.10)),
        ("Tiempo de ciclo -10%", total_veh_diario(ciclo_mult=0.90)),
        ("Horas operación -10% (14.4h)", total_veh_diario(h_op=horas_op * 0.90)),
        ("Horas operación +10% (17.6h)", total_veh_diario(h_op=horas_op * 1.10)),
        ("Capacidad sillas -10% (36)", total_veh_diario(sillas=cap_sillas * 0.90)),
        ("Capacidad sillas +10% (44)", total_veh_diario(sillas=cap_sillas * 1.10)),
    ]
    sens_df = pd.DataFrame([
        {
            "escenario": esc,
            "vehiculos_dia_red": round(val, 1),
            "delta_vehiculos": round(val - base_veh, 1),
            "delta_pct": round((val - base_veh) / base_veh * 100.0, 2),
        }
        for esc, val in sens_rows
    ])
    sens_df.to_csv(OUT_RES_DIR / "q1_sensibilidad_flota.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Q3: Valor del pronóstico (GRU vs GLM en P50, P75, P90, P95 + Ingenuo)
    # ------------------------------------------------------------------
    desp_real = np.ceil(merged["real"] / cap_ef)
    veh_real = np.ceil(desp_real / merged["vueltas_dia"])

    q3_rows = []
    politicas_q3 = [
        ("Ingenuo Estacional (Puntual)", "pred_naive"),
        ("GLM Específico — P50", "p50_glm"),
        ("GLM Específico — P75", "p75_glm"),
        ("GLM Específico — P90", "p90_glm"),
        ("GLM Específico — P95", "p95_glm"),
    ]
    if "p50_dar" in merged.columns:
        politicas_q3.extend([
            ("DeepAR Optimizado — P50", "p50_dar"),
            ("DeepAR Optimizado — P75", "p75_dar"),
            ("DeepAR Optimizado — P90", "p90_dar"),
            ("DeepAR Optimizado — P95", "p95_dar"),
        ])
    politicas_q3.extend([
        ("GRU Global — P50", "p50_gru"),
        ("GRU Global — P75", "p75_gru"),
        ("GRU Global — P90", "p90_gru"),
        ("GRU Global — P95", "p95_gru"),
    ])
    for mod_name, col in politicas_q3:
        desp_plan = np.ceil(merged[col] / cap_ef)
        veh_plan = np.ceil(desp_plan / merged["vueltas_dia"])
        cap_ofertada = desp_plan * cap_ef
        pax_sin_atender = np.maximum(merged["real"] - cap_ofertada, 0.0)
        veh_sobrantes = np.maximum(veh_plan - veh_real, 0.0)
        costo_unmet_m = float(pax_sin_atender.sum() * c_unmet / 1e6)
        costo_idle_m = float(veh_sobrantes.sum() * c_idle / 1e6)
        q3_rows.append({
            "politica": mod_name,
            "pax_sin_atender_total": int(round(pax_sin_atender.sum())),
            "pct_demanda_no_atendida": round(float(pax_sin_atender.sum() / merged["real"].sum() * 100.0), 2),
            "vehiculos_dia_sobrantes": int(round(veh_sobrantes.sum())),
            "costo_no_atendidos_mcop": round(costo_unmet_m, 1),
            "costo_ociosos_mcop": round(costo_idle_m, 1),
            "costo_total_penalizacion_mcop": round(costo_unmet_m + costo_idle_m, 1),
        })
    q3_df = pd.DataFrame(q3_rows)
    q3_df.to_csv(OUT_RES_DIR / "q3_valor_pronostico_gru_vs_glm.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Q4: Temporada alta (Receso escolar W1 y Puentes W2) vs días normales
    # ------------------------------------------------------------------
    q4_rows = []
    for win, mask_pico, etiqueta_pico in [
        ("W1_Oct2025_Receso", merged["es_receso_octubre"] == 1, "Semana de receso (oct 2025)"),
        ("W2_Nov2025_Puentes", merged["es_puente"] == 1, "Días de puente festivo (nov 2025)"),
    ]:
        sw = merged[merged["ventana_test"] == win].copy()
        sw["veh"] = np.ceil(np.ceil(sw["p90_gru"] / cap_ef) / sw["vueltas_dia"])
        sw["cond"] = np.ceil(sw["veh"] * turnos_bus * factor_reserva)
        sw["es_pico"] = mask_pico.loc[sw.index].astype(int)
        diario = sw.groupby(["fecha", "es_pico"]).agg(
            demanda=("p90_gru", "sum"), vehiculos=("veh", "sum"), conductores=("cond", "sum")
        ).reset_index()
        norm = diario[diario["es_pico"] == 0]
        pico = diario[diario["es_pico"] == 1]
        q4_rows.append({
            "ventana": win,
            "temporada_alta": etiqueta_pico,
            "dias_normales": int(len(norm)),
            "dias_pico": int(len(pico)),
            "veh_dia_normal": round(float(norm["vehiculos"].mean()), 1),
            "veh_dia_pico": round(float(pico["vehiculos"].mean()), 1),
            "veh_adicionales_prom": round(float(pico["vehiculos"].mean() - norm["vehiculos"].mean()), 1),
            "veh_adicionales_max_pico": round(float(pico["vehiculos"].max() - norm["vehiculos"].mean()), 1),
            "cond_dia_normal": round(float(norm["conductores"].mean()), 1),
            "cond_dia_pico": round(float(pico["conductores"].mean()), 1),
            "cond_adicionales_prom": round(float(pico["conductores"].mean() - norm["conductores"].mean()), 1),
            "cond_adicionales_max_pico": round(float(pico["conductores"].max() - norm["conductores"].mean()), 1),
            "incremento_veh_pct": round(float((pico["vehiculos"].mean() / norm["vehiculos"].mean() - 1.0) * 100.0), 1),
        })
    q4_df = pd.DataFrame(q4_rows)
    q4_df.to_csv(OUT_RES_DIR / "q4_temporada_alta_vs_normal.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # FIGURAS DE NEGOCIO + ARQUITECTURA
    # ------------------------------------------------------------------
    generar_diagrama_arquitectura_gru(OUT_FIG_DIR / "arquitectura_gru.png")

    plt.rcParams["figure.dpi"] = 140
    # Figura negocio 01: Flota y conductores diarios en W1 (red agregada + Bogotá->Cali)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    dts = pd.to_datetime(q1_diario["fecha"])
    axes[0].plot(dts, q1_diario["vehiculos"], color="#16a34a", lw=2.0, marker="o", ms=3.5, label="Buses requeridos/día")
    axes[0].plot(dts, q1_diario["conductores"], color="#7c3aed", lw=2.0, marker="s", ms=3.2, label="Conductores requeridos/día")
    axes[0].set_title(f"Red agregada ({int(q1_diario['rutas'].iloc[0])} rutas, W1 Oct 2025 · GRU P90)")
    axes[0].set_ylabel("Unidades / personas por día")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8.5)

    r_ej = w_q1[w_q1["ruta_id"] == "11001_76001"].sort_values("fecha")
    dts_r = pd.to_datetime(r_ej["fecha"])
    x = np.arange(len(dts_r))
    axes[1].bar(x - 0.18, r_ej["veh_p90"], width=0.36, color="#22c55e", label="Buses")
    axes[1].bar(x + 0.18, r_ej["cond_p90"], width=0.36, color="#8b5cf6", label="Conductores")
    axes[1].set_xticks(x[::5])
    axes[1].set_xticklabels([d.strftime("%m-%d") for d in dts_r][::5], fontsize=8.5)
    axes[1].set_title("Ruta ejemplo: Bogotá → Cali (11001_76001 · W1 · GRU P90)")
    axes[1].set_ylabel("Unidades / personas por día")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_FIG_DIR / "negocio_01_flota_conductores_30d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figura negocio 02: Sensibilidad de la flota (diagrama de barras de impacto %)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    s_plot = sens_df.sort_values("delta_pct")
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in s_plot["delta_pct"]]
    ax.barh(s_plot["escenario"], s_plot["delta_pct"], color=colors, alpha=0.85)
    ax.axvline(0, color="#0f172a", lw=1.0)
    for idx, (_, r) in enumerate(s_plot.iterrows()):
        off = 0.25 if r["delta_pct"] >= 0 else -0.25
        ha = "left" if r["delta_pct"] >= 0 else "right"
        ax.text(r["delta_pct"] + off, idx, f"{r['delta_pct']:+.1f}% ({r['delta_vehiculos']:+.0f} buses)", va="center", ha=ha, fontsize=8.2)
    ax.set_xlim(s_plot["delta_pct"].min() - 4.2, s_plot["delta_pct"].max() + 4.8)
    ax.set_xlabel("Variación porcentual de la flota diaria requerida (%)")
    ax.set_title(f"Sensibilidad de flota ante variaciones de ±10% (Base GRU P90: {base_veh:,.0f} buses/día)")
    ax.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_FIG_DIR / "negocio_02_sensibilidad_flota.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figura negocio 03: Valor económico del pronóstico (costos apilados GRU vs GLM)
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    y_pos = np.arange(len(q3_df))
    ax.barh(y_pos, q3_df["costo_no_atendidos_mcop"], color="#ef4444", alpha=0.85, label="Costo pasajeros sin atender ($45k COP/pax)")
    ax.barh(y_pos, q3_df["costo_ociosos_mcop"], left=q3_df["costo_no_atendidos_mcop"], color="#38bdf8", alpha=0.85, label="Costo vehículos ociosos ($480k COP/bus-día)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(q3_df["politica"], fontsize=8.8)
    ax.invert_yaxis()
    for i, r in q3_df.iterrows():
        ax.text(r["costo_total_penalizacion_mcop"] + 150, i, f"${r['costo_total_penalizacion_mcop']:,.0f} M COP", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlim(0, q3_df["costo_total_penalizacion_mcop"].max() * 1.18)
    ax.set_xlabel("Costo total de desajuste en periodo de prueba (Millones COP)")
    ax.set_title("Valor económico del pronóstico: GRU Global vs. GLM Específico e Ingenuo (58,590 obs.)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_FIG_DIR / "negocio_03_valor_pronostico_cop.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("=== Q1/Q2 RESUMEN DIARIO W1 (GRU P90) ===")
    print(
        f"Base flota red ({int(q1_diario['rutas'].iloc[0])} rutas) | "
        f"Unidireccional: {q1_diario['vehiculos'].mean():,.1f} buses/dia (pico {int(q1_diario['vehiculos'].max())}), "
        f"{q1_diario['conductores'].mean():,.1f} cond/dia | "
        f"Coordinado por corredor (par_id): {q1_diario['vehiculos_corredor'].mean():,.1f} buses/dia "
        f"(pico {int(q1_diario['vehiculos_corredor'].max())}), {q1_diario['conductores_corredor'].mean():,.1f} cond/dia"
    )
    print("\n=== Q1 SENSIBILIDAD (+/-10%) ===")
    print(sens_df.to_string(index=False))
    print("\n=== Q3 VALOR DEL PRONOSTICO (58,590 OBS.) ===")
    print(q3_df.to_string(index=False))
    print("\n=== Q4 TEMPORADA ALTA VS NORMAL ===")
    print(q4_df.to_string(index=False))
    return {"q1": q1_diario, "sens": sens_df, "q3": q3_df, "q4": q4_df}


if __name__ == "__main__":
    ejecutar_preguntas_negocio()
