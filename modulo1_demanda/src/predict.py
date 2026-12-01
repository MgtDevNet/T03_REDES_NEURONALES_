"""Interfaz de inferencia en vivo del Módulo 1 para la aplicación web unificada.

Expone el contrato exigido por `app/utils/modulos.py` y `modulo1_demanda/README.md`:
    predecir(ruta_id: str, fecha_inicio: str, horizonte: int = 30) -> pd.DataFrame

Carga en vivo el modelo PyTorch guardado (`models/gru/gru_semilla_*.pt` si el ensamble de
30 semillas está presente en disco, o `models/gru/gru_global.pt` — mejor semilla en
validación, semilla 61 — por defecto), construye la ventana histórica de 56 días desde
`data/processed/series_diarias.parquet` y las 12 covariables deterministas de calendario
desde `data/processed/calendario_diario.csv`, y ejecuta el forward pass en CPU.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .gru.dataset import COUNT_FEATURES, DISTANCE_FEATURES, invertir_objetivo_gru
from .gru.model import GRUGlobalCuantiles

MODULE_DIR = Path(__file__).resolve().parents[1]
RUTAS_CSV = MODULE_DIR / "data" / "processed" / "rutas.csv"
CALENDARIO_CSV = MODULE_DIR / "data" / "processed" / "calendario_diario.csv"
SERIES_PARQUET = MODULE_DIR / "data" / "processed" / "series_diarias.parquet"
GRU_MODEL_DIR = MODULE_DIR / "models" / "gru"
GRU_GLOBAL_PT = GRU_MODEL_DIR / "gru_global.pt"
GRU_PREP_JSON = GRU_MODEL_DIR / "preprocesador.json"
GRU_META_JSON = GRU_MODEL_DIR / "metadata.json"
GLM_PRON_CSV = MODULE_DIR / "results" / "pronosticos_30d.csv"
COMP_CSV = MODULE_DIR / "results" / "gru" / "comparacion_pareada_glm_mlp_gru.csv"

VENTANAS_ETIQUETAS: dict[str, tuple[str, str]] = {
    "F1_Abr2026_Futuro": ("2026-03-31", "Pronóstico futuro: 31 mar – 29 abr 2026 (fuera de muestra)"),
    "W3_Mar2026_Reciente": ("2026-03-01", "Evaluación: Marzo 2026 (Operación reciente)"),
    "W2_Nov2025_Puentes": ("2025-10-31", "Evaluación: Oct–Nov 2025 (Puentes festivos)"),
    "W1_Oct2025_Receso": ("2025-10-01", "Evaluación: Octubre 2025 (Receso escolar)"),
}

_FECHA_A_VENTANA: dict[str, str] = {v[0]: k for k, v in VENTANAS_ETIQUETAS.items()}

_SERIES_COLS = [
    "ruta_id",
    "fecha",
    "bloque_id",
    "pasajeros_origen",
    "pasajeros_transito",
    "registros_transito",
    "dia_sin_registro_origen",
    "dia_anomalo_cero_pax",
]


@lru_cache(maxsize=1)
def cargar_rutas() -> pd.DataFrame:
    """Devuelve el catálogo limpio de 853 rutas ordenado por demanda histórica."""
    df = pd.read_csv(RUTAS_CSV, dtype={"ruta_id": str, "divipola_origen": str, "divipola_destino": str})
    return df.sort_values("media_pax_origen_dia", ascending=False).reset_index(drop=True)


@lru_cache(maxsize=1)
def _cargar_mapa_distancias() -> tuple[dict[str, float], float]:
    rutas = cargar_rutas()
    mediana = float(rutas["dist_linea_recta_km"].median())
    mapa = {
        str(r.ruta_id): (float(r.dist_linea_recta_km) if pd.notna(r.dist_linea_recta_km) else mediana)
        for r in rutas[["ruta_id", "dist_linea_recta_km"]].itertuples(index=False)
    }
    return mapa, mediana


@lru_cache(maxsize=1)
def _cargar_calendario() -> pd.DataFrame:
    df = pd.read_csv(CALENDARIO_CSV)
    df["fecha_dt"] = pd.to_datetime(df["fecha"]).dt.normalize()
    df["sin_sem"] = np.sin(2.0 * np.pi * df["dia_semana_num"].to_numpy(dtype=np.float32) / 7.0)
    df["cos_sem"] = np.cos(2.0 * np.pi * df["dia_semana_num"].to_numpy(dtype=np.float32) / 7.0)
    df["sin_anio"] = np.sin(2.0 * np.pi * df["dia_anio"].to_numpy(dtype=np.float32) / 365.25)
    df["cos_anio"] = np.cos(2.0 * np.pi * df["dia_anio"].to_numpy(dtype=np.float32) / 365.25)
    return df.set_index("fecha_dt").sort_index()


@lru_cache(maxsize=1)
def _cargar_series_por_ruta() -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(SERIES_PARQUET, columns=_SERIES_COLS)
    df["ruta_id"] = df["ruta_id"].astype(str)
    df["fecha_dt"] = pd.to_datetime(df["fecha"]).dt.normalize()
    df["dia_sin_registro_transito"] = df["registros_transito"].fillna(0).eq(0).astype("int8")
    df = df.sort_values(["ruta_id", "fecha_dt"])
    return {
        str(rid): grp.set_index("fecha_dt")
        for rid, grp in df.groupby("ruta_id", sort=False)
    }


@lru_cache(maxsize=1)
def _cargar_tabla_glm() -> pd.DataFrame:
    if not GLM_PRON_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(GLM_PRON_CSV, dtype={"ruta_id": str})
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.strftime("%Y-%m-%d")
    return df


@lru_cache(maxsize=1)
def _cargar_bundle_gru() -> dict[str, Any]:
    """Carga en memoria el/los checkpoint(s) PyTorch de la GRU y el preprocesador."""
    if not GRU_PREP_JSON.exists():
        raise FileNotFoundError(f"No se encontró el preprocesador de la GRU en {GRU_PREP_JSON}.")

    prep = json.loads(GRU_PREP_JSON.read_text(encoding="utf-8"))
    seed_files = sorted(GRU_MODEL_DIR.glob("gru_semilla_*.pt"))
    if seed_files:
        ckpt_paths = seed_files
        es_ensamble = True
    elif GRU_GLOBAL_PT.exists():
        ckpt_paths = [GRU_GLOBAL_PT]
        es_ensamble = False
    else:
        raise FileNotFoundError(f"No se encontró ningún checkpoint GRU en {GRU_MODEL_DIR}.")

    modelos: list[GRUGlobalCuantiles] = []
    semillas: list[int] = []
    route_map: dict[str, int] = {}
    config: dict[str, Any] = {}

    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        rmap = {str(k): int(v) for k, v in ckpt["route_map"].items()}
        if not config:
            config = cfg
            route_map = rmap

        model = GRUGlobalCuantiles(
            n_history=len(cfg["history_features"]),
            n_future=len(cfg["future_features"]),
            n_static=len(cfg.get("static_features", [])),
            n_routes=len(rmap),
            horizon=int(cfg["horizon"]),
            quantiles=cfg["quantiles"],
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            route_embed_dim=int(cfg["route_embed_dim"]),
            dropout=float(cfg["dropout"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        modelos.append(model)
        semillas.append(int(ckpt.get("seed", -1)))

    if es_ensamble:
        modelo_nombre = "GRU_Global_Ensamble"
        descripcion = f"GRU global en vivo (ensamble de {len(modelos)} semillas)"
    else:
        s0 = semillas[0]
        modelo_nombre = f"GRU_Global_Semilla{s0}" if s0 >= 0 else "GRU_Global"
        descripcion = f"GRU global en vivo (gru_global.pt · mejor semilla en validación: semilla {s0})"

    return {
        "modelos": modelos,
        "semillas": semillas,
        "route_map": route_map,
        "config": config,
        "prep": prep,
        "es_ensamble": es_ensamble,
        "modelo_nombre": modelo_nombre,
        "descripcion": descripcion,
    }


def info_modelo_activo() -> dict[str, Any]:
    """Devuelve metadatos del modelo PyTorch cargado en vivo para la UI."""
    b = _cargar_bundle_gru()
    return {
        "modelo": b["modelo_nombre"],
        "es_ensamble": b["es_ensamble"],
        "n_modelos": len(b["modelos"]),
        "semillas": list(b["semillas"]),
        "descripcion": b["descripcion"],
    }


def ventanas_disponibles() -> dict[str, tuple[str, str]]:
    """Devuelve diccionario {ventana_id: (fecha_inicio, etiqueta_legible)}."""
    return dict(VENTANAS_ETIQUETAS)


def cargar_comparacion_modelos() -> pd.DataFrame:
    """Devuelve la tabla comparativa pareada GLM vs MLP vs GRU si existe."""
    if COMP_CSV.exists():
        return pd.read_csv(COMP_CSV)
    return pd.DataFrame()


def _construir_tensores_vivo(
    rid: str,
    f_ini_dt: pd.Timestamp,
    horizonte: int,
    bundle: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, pd.DatetimeIndex, np.ndarray]:
    """Construye los tensores normalizados `(x_hist, x_fut, x_static, route_idx)` para inferencia en vivo."""
    cfg = bundle["config"]
    prep = bundle["prep"]
    route_map = bundle["route_map"]

    if rid not in route_map:
        raise ValueError(f"La ruta '{rid}' no está en el vocabulario de embeddings de la GRU.")

    series_map = _cargar_series_por_ruta()
    if rid not in series_map:
        raise ValueError(f"No existen registros históricos en series_diarias.parquet para la ruta '{rid}'.")

    grp = series_map[rid]
    window_size = int(cfg["window_size"])
    hist_dates = pd.date_range(end=f_ini_dt - pd.Timedelta(days=1), periods=window_size, freq="D")

    if not hist_dates.isin(grp.index).all():
        raise ValueError(
            f"La ruta '{rid}' no tiene los {window_size} días históricos continuos previos a '{f_ini_dt.strftime('%Y-%m-%d')}'."
        )

    hist_slice = grp.loc[hist_dates]
    if hist_slice["bloque_id"].nunique() != 1:
        raise ValueError(
            f"La ventana histórica previa a '{f_ini_dt.strftime('%Y-%m-%d')}' para '{rid}' cruza bloques discontinuos."
        )

    history_features = list(cfg["history_features"])
    future_features = list(cfg["future_features"])
    static_features = list(cfg.get("static_features", []))
    target = cfg.get("target", "pasajeros_origen")

    hist_df = hist_slice[history_features].copy()
    if target in hist_df.columns:
        hist_df[target] = hist_df[target].fillna(0.0)
    if "pasajeros_transito" in hist_df.columns:
        hist_df["pasajeros_transito"] = hist_df["pasajeros_transito"].fillna(0.0)

    xh = hist_df.to_numpy(dtype=np.float32)
    if not np.isfinite(xh).all():
        raise ValueError(f"La ventana histórica de la ruta '{rid}' contiene valores no finitos.")

    for j, col in enumerate(history_features):
        if col in COUNT_FEATURES:
            xh[:, j] = np.log1p(np.maximum(xh[:, j], 0.0))
    h_mean = np.asarray(prep["history_mean"], dtype=np.float32)
    h_scale = np.asarray(prep["history_scale"], dtype=np.float32)
    xh = (xh - h_mean[None, :]) / h_scale[None, :]

    fut_dates = pd.date_range(start=f_ini_dt, periods=horizonte, freq="D")
    cal = _cargar_calendario()
    if not fut_dates.isin(cal.index).all():
        raise ValueError(f"El calendario no cubre el horizonte solicitado desde '{f_ini_dt.strftime('%Y-%m-%d')}'.")
    xf = cal.loc[fut_dates, future_features].to_numpy(dtype=np.float32)

    dist_map, dist_med = _cargar_mapa_distancias()
    xs_vals = []
    for col in static_features:
        val = dist_map.get(rid, dist_med) if col == "dist_linea_recta_km" else 0.0
        if col in DISTANCE_FEATURES:
            val = float(np.log1p(max(val, 0.0)))
        xs_vals.append(val)
    xs = np.asarray(xs_vals, dtype=np.float32)
    if xs.size:
        s_mean = np.asarray(prep["static_mean"], dtype=np.float32)
        s_scale = np.asarray(prep["static_scale"], dtype=np.float32)
        xs = (xs - s_mean) / s_scale

    # Valores reales observados (enmascarando días sin reporte o ceros anómalos)
    reales = np.full(horizonte, np.nan, dtype=np.float64)
    presentes = fut_dates.isin(grp.index)
    if presentes.any():
        fut_obs = grp.reindex(fut_dates)
        valido = (
            fut_obs["dia_sin_registro_origen"].fillna(1).eq(0)
            & fut_obs["dia_anomalo_cero_pax"].fillna(0).eq(0)
            & fut_obs["pasajeros_origen"].notna()
        )
        reales[valido.to_numpy()] = fut_obs.loc[valido, "pasajeros_origen"].to_numpy(dtype=np.float64)

    return (
        torch.from_numpy(xh[None, :, :]),
        torch.from_numpy(xf[None, :, :]),
        torch.from_numpy(xs[None, :]),
        torch.tensor([route_map[rid]], dtype=torch.long),
        fut_dates,
        reales,
    )


def _respaldo_glm(rid: str, f_ini: str, horizonte: int) -> pd.DataFrame:
    glm_df = _cargar_tabla_glm()
    if glm_df.empty:
        return pd.DataFrame()
    sub_r = glm_df[glm_df["ruta_id"] == rid].sort_values("fecha")
    if sub_r.empty:
        return pd.DataFrame()
    cand = sub_r[sub_r["fecha"] >= f_ini].head(horizonte)
    if cand.empty or cand["fecha"].iloc[0] != f_ini:
        return pd.DataFrame()
    out = cand[["fecha", "p05", "p10", "p50", "p75", "p90", "p95"]].copy()
    out["real"] = cand["real"].to_numpy() if "real" in cand.columns else float("nan")
    out["ventana_test"] = cand["ventana_test"].astype(str).to_numpy() if "ventana_test" in cand.columns else ""
    out["modelo"] = str(cand["modelo"].iloc[0]) if "modelo" in cand.columns else "GLM_Poisson_Especifico_PorRuta"
    return out.reset_index(drop=True)


def predecir(
    ruta_id: str,
    fecha_inicio: str = "2026-03-01",
    horizonte: int = 30,
) -> pd.DataFrame:
    """Ejecuta inferencia en vivo con la GRU guardada y devuelve pronóstico diario probabilístico.

    Columnas garantizadas: `fecha, p05, p10, p50, p75, p90, p95, real, modelo, ventana_test`
    (incluyendo el contrato mínimo `fecha, p50, p75, p90, p95`).
    """
    rid = str(ruta_id).strip()
    f_ini_dt = pd.Timestamp(fecha_inicio).normalize()
    f_ini = f_ini_dt.strftime("%Y-%m-%d")
    h = max(1, int(horizonte))

    bundle = _cargar_bundle_gru()
    try:
        xh, xf, xs, r_idx, fut_dates, reales = _construir_tensores_vivo(rid, f_ini_dt, h, bundle)
    except ValueError as err:
        # Respaldo puntual al GLM solo para las 4 rutas fuera del vocabulario GRU o sin historia completa
        glm_out = _respaldo_glm(rid, f_ini, h)
        if not glm_out.empty:
            return glm_out
        ventanas_str = ", ".join(f"{k} ({v[0]})" for k, v in VENTANAS_ETIQUETAS.items())
        raise ValueError(f"{err} Ventanas de evaluación sugeridas: {ventanas_str}.") from err

    preds_list = []
    with torch.no_grad():
        for model in bundle["modelos"]:
            out_std = model(xh, xf, xs, r_idx).cpu().numpy()[0]  # [Q, H]
            preds_list.append(invertir_objetivo_gru(out_std, bundle["prep"]))

    preds = np.mean(preds_list, axis=0)  # [Q, H]
    quantiles = [float(q) for q in bundle["config"]["quantiles"]]
    q_cols = [f"p{int(round(q * 100)):02d}" for q in quantiles]

    data: dict[str, Any] = {"fecha": fut_dates.strftime("%Y-%m-%d")}
    for qi, col in enumerate(q_cols):
        data[col] = preds[qi, :].astype(np.float64)
    data["real"] = reales
    data["ventana_test"] = _FECHA_A_VENTANA.get(f_ini, "")
    data["modelo"] = bundle["modelo_nombre"]
    return pd.DataFrame(data)


def ventanas_disponibles_para_ruta(ruta_id: str) -> dict[str, tuple[str, str]]:
    """Filtra las ventanas de evaluación y pronóstico futuro donde `predecir(ruta_id, ...)` tiene historia válida."""
    rid = str(ruta_id).strip()
    bundle = _cargar_bundle_gru()
    disponibles: dict[str, tuple[str, str]] = {}
    for wid, (f_ini, etiqueta) in VENTANAS_ETIQUETAS.items():
        try:
            _construir_tensores_vivo(rid, pd.Timestamp(f_ini).normalize(), 30, bundle)
            disponibles[wid] = (f_ini, etiqueta)
        except ValueError:
            if not _respaldo_glm(rid, f_ini, 30).empty:
                disponibles[wid] = (f_ini, etiqueta)
    return disponibles


def obtener_historia_reciente(ruta_id: str, fecha_inicio: str, dias: int = 14) -> pd.DataFrame:
    """Devuelve los últimos `dias` observados válidos previos a `fecha_inicio` para contextualizar el gráfico."""
    rid = str(ruta_id).strip()
    series_map = _cargar_series_por_ruta()
    if rid not in series_map:
        return pd.DataFrame(columns=["fecha", "pasajeros_origen"])
    f_ini_dt = pd.Timestamp(fecha_inicio).normalize()
    hist_dates = pd.date_range(end=f_ini_dt - pd.Timedelta(days=1), periods=max(1, int(dias)), freq="D")
    grp = series_map[rid].reindex(hist_dates)
    valido = (
        grp["dia_sin_registro_origen"].fillna(1).eq(0)
        & grp["dia_anomalo_cero_pax"].fillna(0).eq(0)
        & grp["pasajeros_origen"].notna()
    )
    out = pd.DataFrame({
        "fecha": hist_dates.strftime("%Y-%m-%d"),
        "pasajeros_origen": np.where(valido.to_numpy(), grp["pasajeros_origen"].to_numpy(dtype=np.float64), np.nan),
    })
    return out.dropna(subset=["pasajeros_origen"]).reset_index(drop=True)
