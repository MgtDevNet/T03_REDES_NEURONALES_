"""Genera y actualiza las figuras del Módulo 1 requeridas por el reporte técnico (blog).

Figuras generadas en `reporte/figuras/`:
1. `m1_eda_06_series_rutas.png` — copia de `eda_06_series_rutas_candidatas.png`
2. `m1_eda_08_descomposicion_stl_bog_cali.png` — descomposición MSTL semanal (7d) + anual (365d)
3. `m1_mlp_arquitectura.png` (+ `figures/mlp/arquitectura_detallada.png`) — 324,996 parámetros
4. `m1_mlp_curvas_entrenamiento.png`, `m1_gru_curvas_entrenamiento.png`, `m1_deepar_curvas_entrenamiento.png`
   — curvas de las 30 semillas con señalización explícita de la parada temprana
5. `m1_error_horizonte_1_30.png` — MAE y Pinball P90 día a día (h = 1..30) para los 5 modelos (muestra pareada)
6. `m1_negocio_04_curva_costo_relativo.png` — curva de decisión del cuantil óptimo según razón c_falta / c_sobra
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL

from modulo1_demanda.src.flota import cargar_config_yaml, estimar_tiempo_ciclo_horas

REPO = Path(__file__).resolve().parents[2]
M1 = REPO / "modulo1_demanda"
FIG_REP = REPO / "reporte" / "figuras"
FIG_REP.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def copiar_series_rutas() -> None:
    src = M1 / "figures" / "eda_06_series_rutas_candidatas.png"
    dst = FIG_REP / "m1_eda_06_series_rutas.png"
    shutil.copy2(src, dst)
    print(f"[OK] {dst.name}")


def generar_mstl_semanal_anual() -> None:
    df = pd.read_parquet(M1 / "data" / "processed" / "series_diarias.parquet")
    sub = df[(df["ruta_id"] == "11001_76001") & (df["bloque_id"] == "B1_2021_2023")].sort_values("fecha").copy()
    sub["fecha"] = pd.to_datetime(sub["fecha"])
    serie = sub.set_index("fecha")["pasajeros_origen"].asfreq("D").interpolate(method="time").bfill().ffill()

    mstl = MSTL(serie, periods=(7, 365))
    res = mstl.fit()

    fig, axes = plt.subplots(5, 1, figsize=(11.5, 8.8), sharex=True)
    componentes = [
        (serie, "Observada\n(pax/día)", "#1d4ed8"),
        (res.trend, "Tendencia", "#0f766e"),
        (res.seasonal["seasonal_7"], "Estacionalidad\nsemanal (7 d)", "#d97706"),
        (res.seasonal["seasonal_365"], "Estacionalidad\nanual (365 d)", "#7c3aed"),
        (res.resid, "Residuo", "#475569"),
    ]
    for ax, (vals, ylabel, color) in zip(axes, componentes):
        if ylabel == "Residuo":
            ax.axhline(0, color="#94a3b8", lw=0.9, ls="--")
            ax.plot(vals.index, vals.values, lw=0.7, color=color, alpha=0.85)
        else:
            ax.plot(vals.index, vals.values, lw=1.1, color=color)
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ax.tick_params(labelsize=8.5)

    axes[0].set_title(
        "Descomposición MSTL (estacionalidad semanal = 7 días y anual = 365 días) — Bogotá → Cali (2021–2023)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    axes[-1].set_xlabel("Fecha", fontsize=9.5)
    fig.tight_layout()
    for out in [FIG_REP / "m1_eda_08_descomposicion_stl_bog_cali.png", M1 / "figures" / "eda_08_descomposicion_stl_bog_cali.png"]:
        fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[OK] m1_eda_08_descomposicion_stl_bog_cali.png (MSTL 7d + 365d)")


def generar_arquitectura_mlp() -> None:
    # Conteo exacto para 853 rutas, W=56, 4 features historia (224), 1 estática, embed=16
    # 853*16 = 13,648; Linear(241->512)=123,904; Linear(512->256)=131,328; Linear(256->128)=32,896; Linear(128->180)=23,220
    total_params = 853 * 16 + (241 * 512 + 512) + (512 * 256 + 256) + (256 * 128 + 128) + (128 * 180 + 180)
    assert total_params == 324996, f"Esperado 324996, obtenido {total_params}"

    fig, ax = plt.subplots(figsize=(13.5, 4.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    ax.grid(False)

    cajas = [
        (0.3, 1.35, 1.85, 1.65, "#eff6ff", "#1d4ed8", "Historia 56 × 4\n224 variables\n(rezagos + flags)"),
        (2.55, 1.35, 1.95, 1.65, "#f0fdf4", "#15803d", "Distancia +\nEmbedding ruta\n1 + 16 (853 rutas)"),
        (4.90, 1.35, 1.75, 1.65, "#fefce8", "#a16207", "Dense 512\nReLU\nDropout 0.20"),
        (7.05, 1.35, 1.75, 1.65, "#fefce8", "#a16207", "Dense 256\nReLU\nDropout 0.20"),
        (9.20, 1.35, 1.75, 1.65, "#fefce8", "#a16207", "Dense 128\nReLU\nDropout 0.20"),
        (11.35, 1.35, 1.90, 1.65, "#faf5ff", "#7e22ce", "Salida cuantílica\n30 días × 6\n180 valores"),
    ]
    for x, y, w, h, fc, ec, txt in cajas:
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a")

    for i in range(len(cajas) - 1):
        x1 = cajas[i][0] + cajas[i][2] + 0.06
        x2 = cajas[i + 1][0] - 0.06
        ym = cajas[i][1] + cajas[i][3] / 2
        ax.annotate("", xy=(x2, ym), xytext=(x1, ym), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334155"))

    ax.text(
        6.75, 3.85,
        "MLP global con rezagos (853 rutas): arquitectura y dimensiones",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color="#0f172a"
    )
    ax.text(
        12.30, 0.85,
        "P05 ≤ P10 ≤ P50 ≤ P75 ≤ P90 ≤ P95\n(incrementos positivos con softplus)",
        ha="center", va="center", fontsize=8.8, color="#475569"
    )
    ax.text(
        6.20, 0.42,
        f"Entrada concatenada = 241  |  Dropout = 0.20 entre capas ocultas  |  {total_params:,} parámetros entrenables",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1e293b"
    )

    fig.tight_layout()
    for out in [FIG_REP / "m1_mlp_arquitectura.png", M1 / "figures" / "mlp" / "arquitectura_detallada.png"]:
        fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] m1_mlp_arquitectura.png ({total_params:,} parámetros)")


def _graficar_curvas_con_parada(
    hist_path: Path,
    seeds_path: Path,
    col_tr: str,
    col_val: str,
    ylabel: str,
    titulo: str,
    out_paths: list[Path],
) -> None:
    hist = pd.read_csv(hist_path)
    seeds = pd.read_csv(seeds_path)

    g_tr = hist.groupby("epoca")[col_tr].agg(["mean", "std"]).reset_index()
    g_va = hist.groupby("epoca")[col_val].agg(["mean", "std"]).reset_index()

    ep_med = float(seeds["mejor_epoca"].median())
    ep_p25 = float(seeds["mejor_epoca"].quantile(0.25))
    ep_p75 = float(seeds["mejor_epoca"].quantile(0.75))
    ep_min = int(seeds["mejor_epoca"].min())
    ep_max = int(seeds["mejor_epoca"].max())

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    # Trayectorias individuales tenues
    for _, grp in hist.groupby("semilla"):
        ax.plot(grp["epoca"], grp[col_tr], color="#93c5fd", lw=0.6, alpha=0.28)
        ax.plot(grp["epoca"], grp[col_val], color="#fca5a5", lw=0.6, alpha=0.28)

    # Medias y bandas ±1 DE
    ax.plot(g_tr["epoca"], g_tr["mean"], color="#1d4ed8", lw=2.2, label="Entrenamiento (media 30 semillas)")
    ax.plot(g_va["epoca"], g_va["mean"], color="#dc2626", lw=2.2, label="Validación (media 30 semillas)")

    # Marcador de parada temprana
    ax.axvspan(ep_p25, ep_p75, color="#16a34a", alpha=0.14, label=f"Parada temprana RIQ (épocas {ep_p25:.0f}–{ep_p75:.0f})")
    ax.axvline(ep_med, color="#15803d", lw=2.0, ls="--", label=f"Mejor época mediana = {ep_med:.0f} (rango {ep_min}–{ep_max})")

    ax.set_title(titulo, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Época", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    fig.tight_layout()
    for p in out_paths:
        fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_paths[0].name} (mejor_epoca mediana={ep_med:.1f}, rango={ep_min}-{ep_max})")


def generar_curvas_con_parada() -> None:
    _graficar_curvas_con_parada(
        M1 / "results" / "mlp" / "historial_entrenamiento.csv",
        M1 / "results" / "mlp" / "metricas_semillas.csv",
        "loss_train", "loss_validacion",
        "Pérdida cuantílica (pinball estandarizada)",
        "Curvas de aprendizaje y parada temprana — MLP global (30 semillas)",
        [FIG_REP / "m1_mlp_curvas_entrenamiento.png"],
    )
    _graficar_curvas_con_parada(
        M1 / "results" / "gru" / "historial_entrenamiento.csv",
        M1 / "results" / "gru" / "metricas_semillas.csv",
        "loss_train", "loss_val",
        "Pérdida cuantílica (pinball estandarizada)",
        "Curvas de aprendizaje y parada temprana — GRU global (30 semillas)",
        [FIG_REP / "m1_gru_curvas_entrenamiento.png", M1 / "figures" / "gru" / "curvas_entrenamiento_gru.png"],
    )
    _graficar_curvas_con_parada(
        M1 / "results" / "deepar_optimizado" / "historial_entrenamiento.csv",
        M1 / "results" / "deepar_optimizado" / "metricas_semillas.csv",
        "nll_train", "nll_validacion",
        "Log-verosimilitud negativa (Binomial Negativa)",
        "Curvas de aprendizaje y parada temprana — DeepAR optimizado (30 semillas)",
        [FIG_REP / "m1_deepar_curvas_entrenamiento.png", M1 / "figures" / "deepar_optimizado" / "curvas_entrenamiento.png"],
    )


def _pinball(y: np.ndarray, qhat: np.ndarray, tau: float) -> float:
    e = y - qhat
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


def generar_error_horizonte_1_30() -> None:
    ref = pd.read_csv(M1 / "results" / "pronosticos_30d.csv", dtype={"ruta_id": str})
    mlp = pd.read_csv(M1 / "results" / "mlp" / "pronosticos.csv", dtype={"ruta_id": str})
    dep = pd.read_csv(M1 / "results" / "deepar_optimizado" / "pronosticos_ensamble_deepar_30_semillas.csv", dtype={"ruta_id": str})
    gru = pd.read_csv(M1 / "results" / "gru" / "pronosticos_30d_gru_ensamble.csv", dtype={"ruta_id": str})

    keys = ["ruta_id", "fecha", "horizonte"]
    # Emparejar exactamente los 4 archivos por (ruta_id, fecha, horizonte)
    m = gru[keys + ["real", "p50", "p90"]].rename(columns={"p50": "gru_p50", "p90": "gru_p90"})
    m = m.merge(dep[keys + ["p50", "p90"]].rename(columns={"p50": "dep_p50", "p90": "dep_p90"}), on=keys, how="inner")
    m = m.merge(mlp[keys + ["p50", "p90"]].rename(columns={"p50": "mlp_p50", "p90": "mlp_p90"}), on=keys, how="inner")
    m = m.merge(
        ref[keys + ["pred_naive", "p50", "p90"]].rename(columns={"p50": "glm_p50", "p90": "glm_p90"}),
        on=keys, how="inner",
    )
    print(f"[INFO] Muestra pareada día 1..30: {len(m):,} observaciones, {m['ruta_id'].nunique()} rutas")

    rows = []
    for h, g in m.groupby("horizonte"):
        y = g["real"].to_numpy()
        rows.append({
            "horizonte": int(h),
            "MAE_Ingenuo": float(np.mean(np.abs(y - g["pred_naive"].to_numpy()))),
            "MAE_GLM": float(np.mean(np.abs(y - g["glm_p50"].to_numpy()))),
            "MAE_MLP": float(np.mean(np.abs(y - g["mlp_p50"].to_numpy()))),
            "MAE_DeepAR": float(np.mean(np.abs(y - g["dep_p50"].to_numpy()))),
            "MAE_GRU": float(np.mean(np.abs(y - g["gru_p50"].to_numpy()))),
            "P90_GLM": _pinball(y, g["glm_p90"].to_numpy(), 0.90),
            "P90_MLP": _pinball(y, g["mlp_p90"].to_numpy(), 0.90),
            "P90_DeepAR": _pinball(y, g["dep_p90"].to_numpy(), 0.90),
            "P90_GRU": _pinball(y, g["gru_p90"].to_numpy(), 0.90),
        })
    res_h = pd.DataFrame(rows).sort_values("horizonte")
    res_h.to_csv(M1 / "results" / "gru" / "error_por_dia_horizonte_1_30.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), sharex=True)
    estilos = [
        ("Ingenuo estacional", "MAE_Ingenuo", None, "#94a3b8", ":", "s"),
        ("MLP global (30 sem.)", "MAE_MLP", "P90_MLP", "#f59e0b", "--", "^"),
        ("GLM Poisson específico", "MAE_GLM", "P90_GLM", "#64748b", "-.", "d"),
        ("DeepAR optimizado (30 sem.)", "MAE_DeepAR", "P90_DeepAR", "#7c3aed", "-", "v"),
        ("GRU global (30 sem.)", "MAE_GRU", "P90_GRU", "#0284c7", "-", "o"),
    ]
    for label, c_mae, c_p90, color, ls, mk in estilos:
        lw = 2.4 if "GRU" in label else 1.7
        ms = 4.5 if "GRU" in label else 3.4
        ax1.plot(res_h["horizonte"], res_h[c_mae], label=label, color=color, ls=ls, marker=mk, lw=lw, ms=ms)
        if c_p90:
            ax2.plot(res_h["horizonte"], res_h[c_p90], label=label, color=color, ls=ls, marker=mk, lw=lw, ms=ms)

    for ax in (ax1, ax2):
        ax.axvline(7.5, color="#cbd5e1", lw=1.0, ls="--")
        ax.axvline(14.5, color="#cbd5e1", lw=1.0, ls="--")
        ax.set_xlabel("Horizonte de pronóstico (día h = 1 a 30)", fontsize=10)
        ax.set_xticks([1, 5, 7, 10, 14, 15, 20, 25, 30])

    ax1.set_title("MAE día a día por horizonte (1–30 días)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("MAE (pasajeros / día)", fontsize=10)
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    ax2.set_title("Pérdida cuantílica P90 día a día (1–30 días)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Pinball P90 (pasajeros / día)", fontsize=10)
    ax2.legend(fontsize=8.2, loc="upper right", frameon=True)

    fig.suptitle(
        f"Desempeño por día de horizonte (h = 1..30) — Muestra pareada ({len(m):,} obs., {m['ruta_id'].nunique()} rutas)",
        fontsize=12, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    fig.savefig(FIG_REP / "m1_error_horizonte_1_30.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] m1_error_horizonte_1_30.png | GRU d1={res_h.iloc[0]['MAE_GRU']:.2f}, d7={res_h.iloc[6]['MAE_GRU']:.2f}, d15={res_h.iloc[14]['MAE_GRU']:.2f}, d30={res_h.iloc[29]['MAE_GRU']:.2f}")


def generar_curva_costo_relativo() -> None:
    cfg = cargar_config_yaml()
    rutas = pd.read_csv(M1 / "data" / "processed" / "rutas.csv", dtype={"ruta_id": str})
    gru = pd.read_csv(M1 / "results" / "gru" / "pronosticos_30d_gru_ensamble.csv", dtype={"ruta_id": str})
    dep = pd.read_csv(M1 / "results" / "deepar_optimizado" / "pronosticos_ensamble_deepar_30_semillas.csv", dtype={"ruta_id": str})
    mlp = pd.read_csv(M1 / "results" / "mlp" / "pronosticos.csv", dtype={"ruta_id": str})
    ref = pd.read_csv(M1 / "results" / "pronosticos_30d.csv", dtype={"ruta_id": str})

    keys = ["ruta_id", "fecha", "horizonte"]
    df = gru.merge(dep[keys], on=keys).merge(mlp[keys], on=keys).merge(ref[keys], on=keys)
    df = df.merge(rutas[["ruta_id", "dist_linea_recta_km"]], on="ruta_id", how="left")

    cap_ef = cfg["vehiculos"]["BUS"]["capacidad_sillas"] * cfg["operacion"]["ocupacion_objetivo"]  # 32 pax/bus
    h_op = float(cfg["operacion"]["horas_operacion_dia"])
    c_ocioso = float(cfg["penalizaciones"]["costo_vehiculo_sobrante_dia_cop"])  # 480,000 COP/bus-día

    vel = float(cfg["operacion"]["velocidad_comercial_kmh"])
    sinuosidad = float(cfg["operacion"]["factor_sinuosidad_vial"])
    t_term = float(cfg["operacion"]["tiempo_terminal_horas"])
    ciclos = 2.0 * ((df["dist_linea_recta_km"].to_numpy(dtype=np.float64) * sinuosidad) / vel + t_term)
    vueltas = h_op / ciclos
    y_real = df["real"].to_numpy(dtype=np.float64)

    # Precalcular (pax_no_atendidos, veh_sobrantes) para cada cuantil de la GRU
    cuantiles = ["p50", "p75", "p90", "p95"]
    stats = {}
    for q in cuantiles:
        yhat = df[q].to_numpy(dtype=np.float64)
        desp_plan = np.ceil(np.maximum(yhat, 0.0) / cap_ef)
        desp_real = np.ceil(np.maximum(y_real, 0.0) / cap_ef)
        cap_ofertada = desp_plan * cap_ef
        pax_sin_atender = float(np.maximum(y_real - cap_ofertada, 0.0).sum())
        veh_plan = np.ceil(desp_plan / vueltas)
        veh_real = np.ceil(desp_real / vueltas)
        veh_sobrantes = float(np.maximum(veh_plan - veh_real, 0.0).sum())
        stats[q] = (pax_sin_atender, veh_sobrantes)

    # Razón r = (c_pax * cap_ef) / c_ocioso  =>  c_pax = r * c_ocioso / cap_ef
    razones = np.linspace(0.5, 8.0, 76)
    costos_m = {q: [] for q in cuantiles}
    optimos = []
    for r in razones:
        c_pax = r * c_ocioso / cap_ef
        best_q, best_c = None, float("inf")
        for q in cuantiles:
            pax_miss, veh_idle = stats[q]
            ctot = (pax_miss * c_pax + veh_idle * c_ocioso) / 1e6
            costos_m[q].append(ctot)
            if ctot < best_c:
                best_c, best_q = ctot, q
        optimos.append(best_q)

    # Detectar puntos de transición
    transiciones = []
    for i in range(1, len(razones)):
        if optimos[i] != optimos[i - 1]:
            transiciones.append((razones[i], optimos[i - 1].upper(), optimos[i].upper()))
    print("[INFO] Transiciones cuantil óptimo (razón r = c_bus_faltante / c_bus_ocioso):", transiciones)

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    colores = {"p50": "#64748b", "p75": "#f59e0b", "p90": "#0284c7", "p95": "#7c3aed"}
    for q in cuantiles:
        ax.plot(razones, costos_m[q], label=f"GRU {q.upper()}", color=colores[q], lw=2.3 if q == "p90" else 1.8)

    # Marcar escenario base r = 3.0 (45,000*32 / 480,000)
    ax.axvline(3.0, color="#dc2626", lw=1.8, ls="--", label="Escenario base (r = 3.0: COP 1.44M falta vs. COP 480k ocio)")
    y_pos_tr = [105000, 105000, 105000]
    for (r_tr, q_from, q_to), y_lbl in zip(transiciones, y_pos_tr):
        ax.axvline(r_tr, color="#94a3b8", lw=1.1, ls=":")
        ax.text(
            r_tr + 0.08, y_lbl, f"{q_from}→{q_to}\n(r ≈ {r_tr:.1f})",
            fontsize=8.5, color="#1e293b", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )

    ax.set_title(
        "Curva de decisión: costo total de desajuste según costo relativo (quedarse corto vs. sobrar flota)",
        fontsize=11.3, fontweight="bold"
    )
    ax.set_xlabel("Razón de costo relativo  r = costo de bus faltante / costo de bus ocioso", fontsize=10)
    ax.set_ylabel("Costo total de desajuste (millones de COP)", fontsize=10)
    ax.legend(fontsize=8.6, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_REP / "m1_negocio_04_curva_costo_relativo.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[OK] m1_negocio_04_curva_costo_relativo.png")


def main() -> None:
    copiar_series_rutas()
    generar_mstl_semanal_anual()
    generar_arquitectura_mlp()
    generar_curvas_con_parada()
    generar_error_horizonte_1_30()
    generar_curva_costo_relativo()
    print("Todas las figuras del blog (Módulo 1) generadas correctamente.")


if __name__ == "__main__":
    main()
