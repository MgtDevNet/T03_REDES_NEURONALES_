"""Interfaz de inferencia del Módulo 1 para la aplicación web unificada.

Expone el contrato exigido por `app/utils/modulos.py` y `modulo1_demanda/README.md`:
    predecir(ruta_id: str, fecha_inicio: str, horizonte: int = 30) -> pd.DataFrame

Usa el modelo ganador actual del Módulo 1 (**GRU Global Ensamble — 30 semillas**,
MAE = 51.41, MASE = 0.8037) con respaldo automático al modelo de referencia
(`GLM_Poisson_Especifico_PorRuta`) en caso de rutas sin ventana completa de 30 días.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
RUTAS_CSV = MODULE_DIR / "data" / "processed" / "rutas.csv"
CALENDARIO_CSV = MODULE_DIR / "data" / "processed" / "calendario_diario.csv"
GRU_ENSAMBLE_CSV = MODULE_DIR / "results" / "gru" / "pronosticos_30d_gru_ensamble.csv"
GLM_PRON_CSV = MODULE_DIR / "results" / "pronosticos_30d.csv"
COMP_CSV = MODULE_DIR / "results" / "gru" / "comparacion_pareada_glm_mlp_gru.csv"

MODELO_ACTIVO = "GRU_Global_Ensamble"

VENTANAS_ETIQUETAS: dict[str, tuple[str, str]] = {
    "W3_Mar2026_Reciente": ("2026-03-01", "Marzo 2026 (Operación reciente)"),
    "W2_Nov2025_Puentes": ("2025-10-31", "Oct–Nov 2025 (Puentes festivos)"),
    "W1_Oct2025_Receso": ("2025-10-01", "Octubre 2025 (Receso escolar)"),
}


@lru_cache(maxsize=1)
def cargar_rutas() -> pd.DataFrame:
    """Devuelve el catálogo limpio de 853 rutas ordenado por demanda histórica."""
    df = pd.read_csv(RUTAS_CSV, dtype={"ruta_id": str, "divipola_origen": str, "divipola_destino": str})
    return df.sort_values("media_pax_origen_dia", ascending=False).reset_index(drop=True)


@lru_cache(maxsize=1)
def _cargar_tabla_gru() -> pd.DataFrame:
    if not GRU_ENSAMBLE_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(GRU_ENSAMBLE_CSV, dtype={"ruta_id": str})
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.strftime("%Y-%m-%d")
    return df


@lru_cache(maxsize=1)
def _cargar_tabla_glm() -> pd.DataFrame:
    if not GLM_PRON_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(GLM_PRON_CSV, dtype={"ruta_id": str})
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.strftime("%Y-%m-%d")
    return df


def ventanas_disponibles() -> dict[str, tuple[str, str]]:
    """Devuelve diccionario {ventana_id: (fecha_inicio, etiqueta_legible)}."""
    return dict(VENTANAS_ETIQUETAS)


def cargar_comparacion_modelos() -> pd.DataFrame:
    """Devuelve la tabla comparativa pareada GLM vs MLP vs GRU si existe."""
    if COMP_CSV.exists():
        return pd.read_csv(COMP_CSV)
    return pd.DataFrame()


def predecir(
    ruta_id: str,
    fecha_inicio: str = "2026-03-01",
    horizonte: int = 30,
) -> pd.DataFrame:
    """Devuelve el pronóstico probabilístico diario para una ruta y horizonte dado.

    Columnas garantizadas: `fecha, p05, p10, p50, p75, p90, p95, real, modelo, ventana_test`
    (incluyendo el contrato mínimo `fecha, p50, p75, p90, p95`).
    """
    rid = str(ruta_id).strip()
    f_ini = pd.Timestamp(fecha_inicio).strftime("%Y-%m-%d")
    h = max(1, int(horizonte))

    # 1. Buscar primero en el modelo ganador (GRU Global Ensamble - 30 semillas)
    gru_df = _cargar_tabla_gru()
    sub = pd.DataFrame()
    modelo_usado = MODELO_ACTIVO

    if not gru_df.empty:
        sub_r = gru_df[gru_df["ruta_id"] == rid].sort_values("fecha")
        if not sub_r.empty:
            cand = sub_r[sub_r["fecha"] >= f_ini].head(h)
            if not cand.empty and cand["fecha"].iloc[0] == f_ini:
                sub = cand.copy()

    # 2. Respaldo automático con GLM Específico si la ruta tuvo ventana incompleta en GRU
    if sub.empty:
        glm_df = _cargar_tabla_glm()
        if not glm_df.empty:
            sub_r = glm_df[glm_df["ruta_id"] == rid].sort_values("fecha")
            if not sub_r.empty:
                cand = sub_r[sub_r["fecha"] >= f_ini].head(h)
                if not cand.empty and cand["fecha"].iloc[0] == f_ini:
                    sub = cand.copy()
                    modelo_usado = str(sub["modelo"].iloc[0]) if "modelo" in sub.columns else "GLM_Poisson_Especifico_PorRuta"

    if sub.empty:
        ventanas_str = ", ".join(f"{k} ({v[0]})" for k, v in VENTANAS_ETIQUETAS.items())
        raise ValueError(
            f"No existen pronósticos precalculados para la ruta '{rid}' iniciando exactamente en '{f_ini}'. "
            f"Ventanas disponibles: {ventanas_str}."
        )

    out = sub[["fecha", "p05", "p10", "p50", "p75", "p90", "p95"]].copy()
    out["real"] = sub["real"].to_numpy() if "real" in sub.columns else float("nan")
    out["ventana_test"] = sub["ventana_test"].astype(str).to_numpy() if "ventana_test" in sub.columns else ""
    out["modelo"] = modelo_usado
    return out.reset_index(drop=True)
