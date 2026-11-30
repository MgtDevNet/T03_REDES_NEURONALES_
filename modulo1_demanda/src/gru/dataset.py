"""Preparación de ventanas (historia + futuro de calendario) y escalado train-only para GRU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..features import particionar_ventanas, validar_serie

MODULE_DIR = Path(__file__).resolve().parents[2]
SERIES_PATH = MODULE_DIR / "data" / "processed" / "series_diarias.parquet"
ROUTES_PATH = MODULE_DIR / "data" / "processed" / "rutas.csv"

COUNT_FEATURES = {"pasajeros_origen", "pasajeros_transito"}
BINARY_FLAGS = {
    "dia_sin_registro_origen",
    "dia_sin_registro_transito",
    "dia_anomalo_cero_pax",
    "es_fin_semana",
    "es_festivo",
    "es_vispera_festivo",
    "es_puente",
    "es_semana_santa",
    "es_receso_octubre",
    "es_temporada_fin_anio",
    "es_temporada_mitad_anio",
}
CYCLIC_FEATURES = {"sin_sem", "cos_sem", "sin_anio", "cos_anio"}
DISTANCE_FEATURES = {"dist_linea_recta_km"}


def _agregar_ciclicas_y_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "dia_sin_registro_origen" not in out.columns and "registros_origen" in out.columns:
        out["dia_sin_registro_origen"] = out["registros_origen"].fillna(0).eq(0).astype("int8")
    if "dia_sin_registro_transito" not in out.columns and "registros_transito" in out.columns:
        out["dia_sin_registro_transito"] = out["registros_transito"].fillna(0).eq(0).astype("int8")
    if "dia_anomalo_cero_pax" not in out.columns:
        out["dia_anomalo_cero_pax"] = (
            (out.get("despachos_origen", 0) > 0) & (out["pasajeros_origen"].fillna(0) == 0)
        ).astype("int8")

    if "dia_semana_num" not in out.columns:
        out["dia_semana_num"] = pd.to_datetime(out["fecha"]).dt.dayofweek
    if "dia_anio" not in out.columns:
        out["dia_anio"] = pd.to_datetime(out["fecha"]).dt.dayofyear

    out["sin_sem"] = np.sin(2.0 * np.pi * out["dia_semana_num"].to_numpy(dtype=np.float32) / 7.0)
    out["cos_sem"] = np.cos(2.0 * np.pi * out["dia_semana_num"].to_numpy(dtype=np.float32) / 7.0)
    out["sin_anio"] = np.sin(2.0 * np.pi * out["dia_anio"].to_numpy(dtype=np.float32) / 365.25)
    out["cos_anio"] = np.cos(2.0 * np.pi * out["dia_anio"].to_numpy(dtype=np.float32) / 365.25)
    return out


def construir_ventanas_seq2seq(
    df: pd.DataFrame,
    window_size: int,
    horizon: int,
    history_features: list[str],
    future_features: list[str],
    target: str = "pasajeros_origen",
    static_features: list[str] | None = None,
    stride: int = 7,
    origin_dates: list[str] | None = None,
):
    """Construye tensores `(X_hist, X_fut, X_static, Y, meta)` sin cruzar bloques.

    Descarta ventanas si algún día futuro del horizonte tiene `dia_sin_registro_origen == 1`
    o `dia_anomalo_cero_pax == 1` (manteniendo el mismo criterio de calidad de observaciones).
    """
    static_features = static_features or []
    fechas_forzadas = {pd.Timestamp(f).normalize() for f in (origin_dates or [])}

    Xh, Xf, Xs, Y, meta = [], [], [], [], []
    for (ruta, bloque), grupo in df.groupby(["ruta_id", "bloque_id"], sort=False):
        grupo = grupo.sort_values("fecha").reset_index(drop=True)
        fechas = grupo["fecha"].to_numpy(dtype="datetime64[D]")

        # En entrada histórica se reemplaza NaN en target por 0.0 (acompañado del flag binario)
        hist_df = grupo[history_features].copy()
        if target in hist_df.columns:
            hist_df[target] = hist_df[target].fillna(0.0)
        val_hist = hist_df.to_numpy(dtype=np.float32)
        val_fut = grupo[future_features].to_numpy(dtype=np.float32)
        objetivo = grupo[target].to_numpy(dtype=np.float32)
        estaticas = (
            grupo.iloc[0][static_features].to_numpy(dtype=np.float32)
            if static_features
            else np.empty(0, dtype=np.float32)
        )

        sin_reg_arr = grupo["dia_sin_registro_origen"].fillna(1).astype(bool).to_numpy()
        anom_arr = (
            grupo["dia_anomalo_cero_pax"].fillna(0).astype(bool).to_numpy()
            if "dia_anomalo_cero_pax" in grupo.columns
            else np.zeros(len(grupo), dtype=bool)
        )

        for end in range(window_size - 1, len(grupo) - horizon):
            fecha_origen = pd.Timestamp(grupo.loc[end, "fecha"]).normalize()
            if (end - (window_size - 1)) % stride != 0 and fecha_origen not in fechas_forzadas:
                continue

            start = end - window_size + 1
            stop = end + horizon + 1

            if (np.diff(fechas[start : end + 1]) != np.timedelta64(1, "D")).any():
                continue
            if (np.diff(fechas[end + 1 : stop]) != np.timedelta64(1, "D")).any():
                continue
            if fechas[end + 1] - fechas[end] != np.timedelta64(1, "D"):
                continue

            # Exigir observaciones válidas en todo el horizonte objetivo
            if sin_reg_arr[end + 1 : stop].any() or anom_arr[end + 1 : stop].any():
                continue
            if not np.isfinite(val_hist[start : end + 1]).all():
                continue
            if not np.isfinite(val_fut[end + 1 : stop]).all():
                continue
            if not np.isfinite(objetivo[end + 1 : stop]).all():
                continue
            if not np.isfinite(estaticas).all():
                continue

            Xh.append(val_hist[start : end + 1])
            Xf.append(val_fut[end + 1 : stop])
            Xs.append(estaticas)
            Y.append(objetivo[end + 1 : stop])
            meta.append({
                "ruta_id": str(ruta),
                "bloque_id": bloque,
                "fecha_origen": fecha_origen,
                "fecha_inicio": pd.Timestamp(grupo.loc[end + 1, "fecha"]).normalize(),
                "fecha_fin": pd.Timestamp(grupo.loc[end + horizon, "fecha"]).normalize(),
            })

    if not Xh:
        raise ValueError("No se construyeron ventanas válidas para la GRU.")

    return (
        np.asarray(Xh, dtype=np.float32),
        np.asarray(Xf, dtype=np.float32),
        np.asarray(Xs, dtype=np.float32),
        np.asarray(Y, dtype=np.float32),
        pd.DataFrame(meta),
    )


def cargar_datos_gru(config: dict) -> dict[str, tuple]:
    """Carga series limpias y construye particiones `train`, `val` y `test` para la GRU."""
    import polars as pl

    history_features = list(config["history_features"])
    future_features = list(config["future_features"])
    static_features = list(config.get("static_features", []))
    target = config.get("target", "pasajeros_origen")

    rutas = pd.read_csv(ROUTES_PATH, dtype={"ruta_id": str})
    route_ids_cfg = config.get("route_ids")
    if route_ids_cfg:
        route_ids_cfg = [str(r) for r in route_ids_cfg]
        rutas = rutas[rutas["ruta_id"].isin(route_ids_cfg)].copy()

    df = pl.read_parquet(SERIES_PATH).to_pandas()
    df["ruta_id"] = df["ruta_id"].astype(str)
    if route_ids_cfg:
        df = df[df["ruta_id"].isin(route_ids_cfg)].copy()

    df = df.merge(rutas[["ruta_id"] + static_features], on="ruta_id", how="left", validate="many_to_one")
    df = _agregar_ciclicas_y_flags(df)
    df = validar_serie(df, target=target)

    for col in static_features:
        if df[col].isna().any():
            df[col] = df[col].fillna(float(rutas[col].median()))

    temporal_split = config["temporal_split"]
    test_origins = [w["origin"] for w in temporal_split.get("test_windows", [])]

    xh, xf, xs, y, meta = construir_ventanas_seq2seq(
        df=df,
        window_size=int(config["window_size"]),
        horizon=int(config["horizon"]),
        history_features=history_features,
        future_features=future_features,
        target=target,
        static_features=static_features,
        stride=int(config.get("window_stride", 7)),
        origin_dates=test_origins,
    )
    particiones = particionar_ventanas(meta, temporal_split, int(config["horizon"]))
    return {
        nombre: (xh[mask], xf[mask], xs[mask], y[mask], meta_part)
        for nombre, (mask, meta_part) in particiones.items()
    }


def _log_transform_base(xh, xs, y, history_features, static_features):
    xh_out = np.asarray(xh, dtype=np.float32).copy()
    xs_out = np.asarray(xs, dtype=np.float32).copy()
    y_out = np.log1p(np.maximum(np.asarray(y, dtype=np.float32), 0.0))

    for j, col in enumerate(history_features):
        if col in COUNT_FEATURES:
            xh_out[:, :, j] = np.log1p(np.maximum(xh_out[:, :, j], 0.0))
    for j, col in enumerate(static_features):
        if col in DISTANCE_FEATURES:
            xs_out[:, j] = np.log1p(np.maximum(xs_out[:, j], 0.0))
    return xh_out, xs_out, y_out


def ajustar_preprocesador_gru(train_part: tuple, history_features: list[str], static_features: list[str]) -> dict:
    """Ajusta medias y desviaciones estándar exclusivamente sobre `train`."""
    xh, _, xs, y, meta = train_part
    xh_t, xs_t, y_t = _log_transform_base(xh, xs, y, history_features, static_features)

    h_mean = np.zeros(len(history_features), dtype=np.float64)
    h_scale = np.ones(len(history_features), dtype=np.float64)
    for j, col in enumerate(history_features):
        if col not in BINARY_FLAGS and col not in CYCLIC_FEATURES:
            vals = xh_t[:, :, j].reshape(-1)
            h_mean[j] = float(vals.mean())
            s = float(vals.std(ddof=0))
            h_scale[j] = s if s >= 1e-8 else 1.0

    s_mean = np.zeros(len(static_features), dtype=np.float64)
    s_scale = np.ones(len(static_features), dtype=np.float64)
    unique_idx = meta.reset_index(drop=True).drop_duplicates("ruta_id").index.to_numpy()
    for j, col in enumerate(static_features):
        if col not in BINARY_FLAGS:
            vals = xs_t[unique_idx, j]
            s_mean[j] = float(vals.mean())
            s = float(vals.std(ddof=0))
            s_scale[j] = s if s >= 1e-8 else 1.0

    y_mean = float(y_t.mean())
    y_scale = float(y_t.std(ddof=0))
    if y_scale < 1e-8:
        y_scale = 1.0

    return {
        "history_features": list(history_features),
        "static_features": list(static_features),
        "history_mean": h_mean.tolist(),
        "history_scale": h_scale.tolist(),
        "static_mean": s_mean.tolist(),
        "static_scale": s_scale.tolist(),
        "target_log1p_mean": y_mean,
        "target_log1p_scale": y_scale,
        "ajustado_con": "train",
        "n_ventanas_train": int(len(y)),
    }


def transformar_particion_gru(part: tuple, prep: dict, history_features: list[str], static_features: list[str]):
    """Transforma `(X_hist, X_fut, X_static, Y)` usando parámetros fijos de `train`."""
    xh, xf, xs, y, _ = part
    xh_t, xs_t, y_t = _log_transform_base(xh, xs, y, history_features, static_features)
    xh_t = (xh_t - np.asarray(prep["history_mean"], dtype=np.float32)[None, None, :]) / np.asarray(
        prep["history_scale"], dtype=np.float32
    )[None, None, :]
    if xs_t.shape[1]:
        xs_t = (xs_t - np.asarray(prep["static_mean"], dtype=np.float32)[None, :]) / np.asarray(
            prep["static_scale"], dtype=np.float32
        )[None, :]
    y_t = (y_t - float(prep["target_log1p_mean"])) / float(prep["target_log1p_scale"])
    # X_fut contiene solo variables cíclicas [-1, 1] y binarias {0, 1}
    return xh_t.astype(np.float32), np.asarray(xf, dtype=np.float32), xs_t.astype(np.float32), y_t.astype(np.float32)


def invertir_objetivo_gru(y_std: np.ndarray, prep: dict) -> np.ndarray:
    y_log = np.asarray(y_std, dtype=np.float64) * float(prep["target_log1p_scale"]) + float(prep["target_log1p_mean"])
    return np.maximum(np.expm1(np.clip(y_log, 0.0, 30.0)), 0.0)
