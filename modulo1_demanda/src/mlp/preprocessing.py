"""Preprocesamiento reproducible del MLP, ajustado exclusivamente con train."""
from __future__ import annotations

import numpy as np

COUNT_FEATURES = {"pasajeros_origen", "pasajeros_transito"}
MISSING_FLAGS = {"dia_sin_registro_origen", "dia_sin_registro_transito"}
DISTANCE_FEATURES = {"dist_linea_recta_km"}


def _media_escala(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("No se puede ajustar el escalador: hay valores vacíos o no finitos.")
    mean = float(values.mean())
    scale = float(values.std(ddof=0))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return mean, scale


def _transformacion_base(
    x_hist: np.ndarray,
    x_static: np.ndarray,
    y: np.ndarray,
    history_features: list[str],
    static_features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica log1p a conteos/distancia y deja indicadores binarios sin transformar."""
    xh = np.asarray(x_hist, dtype=np.float32).copy()
    xs = np.asarray(x_static, dtype=np.float32).copy()
    target = np.asarray(y, dtype=np.float32).copy()

    if not np.isfinite(xh).all() or not np.isfinite(xs).all() or not np.isfinite(target).all():
        raise ValueError("Hay valores no finitos antes del preprocesamiento.")
    if np.any(target < 0):
        raise ValueError("La variable objetivo contiene valores negativos; no se puede aplicar log1p.")
    target = np.log1p(target)

    for j, name in enumerate(history_features):
        if name in COUNT_FEATURES:
            if np.any(xh[:, :, j] < 0):
                raise ValueError(f"La variable histórica '{name}' contiene valores negativos.")
            xh[:, :, j] = np.log1p(xh[:, :, j])
        elif name in MISSING_FLAGS:
            if not np.isin(np.unique(xh[:, :, j]), [0.0, 1.0]).all():
                raise ValueError(f"El indicador '{name}' debe contener únicamente 0 y 1.")

    for j, name in enumerate(static_features):
        if name in DISTANCE_FEATURES:
            if np.any(xs[:, j] < 0):
                raise ValueError(f"La variable estática '{name}' contiene distancias negativas.")
            xs[:, j] = np.log1p(xs[:, j])
        elif name in MISSING_FLAGS:
            if not np.isin(np.unique(xs[:, j]), [0.0, 1.0]).all():
                raise ValueError(f"El indicador estático '{name}' debe contener únicamente 0 y 1.")

    return xh, xs, target


def ajustar_preprocesador(
    train_part: tuple,
    history_features: list[str],
    static_features: list[str],
) -> dict:
    """Ajusta medias/desviaciones usando solo ventanas de entrenamiento."""
    x_hist, x_static, y, meta = train_part
    xh, xs, yt = _transformacion_base(
        x_hist, x_static, y, history_features, static_features
    )

    hist_mean = np.zeros(len(history_features), dtype=np.float64)
    hist_scale = np.ones(len(history_features), dtype=np.float64)
    for j, name in enumerate(history_features):
        if name not in MISSING_FLAGS:
            hist_mean[j], hist_scale[j] = _media_escala(xh[:, :, j].reshape(-1))

    static_mean = np.zeros(len(static_features), dtype=np.float64)
    static_scale = np.ones(len(static_features), dtype=np.float64)
    for j, name in enumerate(static_features):
        if name not in MISSING_FLAGS:
            # Una fila por ruta evita ponderar una ruta por tener más ventanas.
            if meta is not None and "ruta_id" in meta:
                unique_idx = meta.reset_index(drop=True).drop_duplicates("ruta_id").index.to_numpy()
                values = xs[unique_idx, j]
            else:
                values = xs[:, j]
            static_mean[j], static_scale[j] = _media_escala(values)

    target_mean, target_scale = _media_escala(yt.reshape(-1))
    return {
        "version": 1,
        "history_features": list(history_features),
        "static_features": list(static_features),
        "history_mean": hist_mean.tolist(),
        "history_scale": hist_scale.tolist(),
        "static_mean": static_mean.tolist(),
        "static_scale": static_scale.tolist(),
        "target_log1p_mean": target_mean,
        "target_log1p_scale": target_scale,
        "ajustado_con": "train",
        "n_ventanas_train": int(len(y)),
    }


def transformar_particion(
    part: tuple,
    preprocessor: dict,
    history_features: list[str],
    static_features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transforma una partición usando exclusivamente los parámetros aprendidos en train."""
    x_hist, x_static, y, _ = part
    if list(history_features) != preprocessor["history_features"]:
        raise ValueError("El orden de history_features no coincide con el preprocesador.")
    if list(static_features) != preprocessor["static_features"]:
        raise ValueError("El orden de static_features no coincide con el preprocesador.")

    xh, xs, yt = _transformacion_base(
        x_hist, x_static, y, history_features, static_features
    )
    xh = (xh - np.asarray(preprocessor["history_mean"], dtype=np.float32)[None, None, :]) / np.asarray(
        preprocessor["history_scale"], dtype=np.float32
    )[None, None, :]
    if xs.shape[1]:
        xs = (xs - np.asarray(preprocessor["static_mean"], dtype=np.float32)[None, :]) / np.asarray(
            preprocessor["static_scale"], dtype=np.float32
        )[None, :]
    yt = (yt - float(preprocessor["target_log1p_mean"])) / float(
        preprocessor["target_log1p_scale"]
    )
    return xh.astype(np.float32), xs.astype(np.float32), yt.astype(np.float32)


def invertir_objetivo(y_estandarizado: np.ndarray, preprocessor: dict) -> np.ndarray:
    """Devuelve conteos originales desde la escala estandarizada de log1p."""
    y_log = (
        np.asarray(y_estandarizado, dtype=np.float64)
        * float(preprocessor["target_log1p_scale"])
        + float(preprocessor["target_log1p_mean"])
    )
    # El objetivo es no negativo. El límite superior solo evita overflow numérico.
    return np.maximum(np.expm1(np.clip(y_log, 0.0, 30.0)), 0.0)
