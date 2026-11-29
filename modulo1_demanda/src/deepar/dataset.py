"""Datos y ventanas para DeepAR, reutilizando la partición temporal del MLP."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from ..mlp.dataset import cargar_datos
from ..mlp.preprocessing import ajustar_preprocesador, transformar_particion

MODULE_DIR = Path(__file__).resolve().parents[2]
CALENDAR_PATH = MODULE_DIR / "data" / "processed" / "calendario_diario.csv"

# Variables determinísticas que están disponibles antes de emitir el pronóstico.
DEFAULT_CALENDAR_FEATURES = [
    "sin_dia_semana",
    "cos_dia_semana",
    "sin_dia_anio",
    "cos_dia_anio",
    "es_fin_semana",
    "es_festivo",
    "es_lunes_festivo",
    "es_vispera_festivo",
    "es_puente",
    "es_semana_santa",
    "es_receso_octubre",
    "es_temporada_fin_anio",
    "es_temporada_mitad_anio",
]
BINARY_CALENDAR_FEATURES = {
    "es_fin_semana", "es_festivo", "es_lunes_festivo", "es_vispera_festivo",
    "es_puente", "es_semana_santa", "es_receso_octubre",
    "es_temporada_fin_anio", "es_temporada_mitad_anio",
}


class VentanasDeepARDataset(TensorDataset):
    """Dataset tensorial con historia, covariables futuras y objetivo en conteos."""


def cargar_calendario(path: str | Path = CALENDAR_PATH) -> pd.DataFrame:
    """Carga y deriva covariables cíclicas/binares a partir del calendario del proyecto."""
    path = Path(path).expanduser()
    if not path.is_absolute() and not path.is_file():
        path = MODULE_DIR / path
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró {path}. Ejecute el generador de calendario del módulo 1 "
            "o restaure data/processed/calendario_diario.csv."
        )

    calendar = pd.read_csv(path, parse_dates=["fecha"])
    required = {
        "fecha", "dia_semana_num", "dia_anio", "es_fin_semana", "es_festivo",
        "es_lunes_festivo", "es_vispera_festivo", "es_puente", "es_semana_santa",
        "es_receso_octubre", "es_temporada_fin_anio", "es_temporada_mitad_anio",
    }
    missing = required - set(calendar.columns)
    if missing:
        raise ValueError(f"Faltan columnas en calendario_diario.csv: {sorted(missing)}")

    calendar["fecha"] = pd.to_datetime(calendar["fecha"], errors="raise").dt.normalize()
    if calendar["fecha"].duplicated().any():
        raise ValueError("calendario_diario.csv contiene fechas duplicadas.")

    weekday = calendar["dia_semana_num"].to_numpy(dtype=float)
    day_year = calendar["dia_anio"].to_numpy(dtype=float)
    calendar["sin_dia_semana"] = np.sin(2.0 * np.pi * weekday / 7.0)
    calendar["cos_dia_semana"] = np.cos(2.0 * np.pi * weekday / 7.0)
    calendar["sin_dia_anio"] = np.sin(2.0 * np.pi * day_year / 365.25)
    calendar["cos_dia_anio"] = np.cos(2.0 * np.pi * day_year / 365.25)

    for name in BINARY_CALENDAR_FEATURES:
        values = calendar[name].fillna(0).to_numpy(dtype=float)
        if not np.isin(np.unique(values), [0.0, 1.0]).all():
            raise ValueError(f"La covariable de calendario '{name}' debe ser binaria.")
        calendar[name] = values
    return calendar


def construir_matrices_calendario(
    meta: pd.DataFrame,
    window_size: int,
    horizon: int,
    calendar_features: list[str] | None = None,
    calendar_path: str | Path = CALENDAR_PATH,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Construye matrices calendario pasadas y futuras alineadas con cada ventana.

    Las fechas se derivan de fecha_origen; no se consulta ningún dato futuro de demanda.
    Devuelve (calendario_historia, calendario_futuro, nombres_de_features).
    """
    if window_size <= 0 or horizon <= 0:
        raise ValueError("window_size y horizon deben ser positivos.")
    if meta.empty:
        raise ValueError("No se pueden construir covariables para metadatos vacíos.")

    features = list(calendar_features or DEFAULT_CALENDAR_FEATURES)
    if not features or len(features) != len(set(features)):
        raise ValueError("calendar_features debe contener nombres únicos y no estar vacío.")

    calendar = cargar_calendario(calendar_path)
    missing = set(features) - set(calendar.columns)
    if missing:
        raise ValueError(f"Covariables calendario no disponibles: {sorted(missing)}")

    lookup = calendar.set_index("fecha")[features].sort_index()
    past_rows: list[np.ndarray] = []
    future_rows: list[np.ndarray] = []
    for origin_value in pd.to_datetime(meta["fecha_origen"], errors="raise"):
        origin = pd.Timestamp(origin_value).normalize()
        past_dates = pd.date_range(end=origin, periods=window_size, freq="D")
        future_dates = pd.date_range(
            start=origin + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        past_values = lookup.reindex(past_dates)
        future_values = lookup.reindex(future_dates)
        if past_values.isna().any().any() or future_values.isna().any().any():
            missing_dates = past_values.index[past_values.isna().any(axis=1)].union(
                future_values.index[future_values.isna().any(axis=1)]
            )
            raise ValueError(
                "El calendario no cubre todas las fechas de una ventana. "
                f"Ejemplos: {[d.date().isoformat() for d in missing_dates[:5]]}"
            )
        past_rows.append(past_values.to_numpy(dtype=np.float32))
        future_rows.append(future_values.to_numpy(dtype=np.float32))

    past = np.asarray(past_rows, dtype=np.float32)
    future = np.asarray(future_rows, dtype=np.float32)
    if not np.isfinite(past).all() or not np.isfinite(future).all():
        raise ValueError("Hay valores no finitos en las covariables de calendario.")
    return past, future, features


def estandarizar_historia_objetivo(
    x_hist_scaled: np.ndarray,
    x_hist_raw: np.ndarray,
    target_index: int,
    preprocessor: dict,
) -> np.ndarray:
    """Alinea el canal de demanda histórica con la escala autoregresiva del target."""
    transformed = np.asarray(x_hist_scaled, dtype=np.float32).copy()
    raw = np.asarray(x_hist_raw, dtype=np.float32)
    if transformed.ndim != 3 or raw.shape != transformed.shape:
        raise ValueError("Las historias transformada y original deben tener la misma forma [N, W, F].")
    if not 0 <= int(target_index) < transformed.shape[2]:
        raise ValueError("target_index no identifica un canal de historia válido.")
    if np.any(raw[:, :, target_index] < 0) or not np.isfinite(raw[:, :, target_index]).all():
        raise ValueError("La historia de la variable objetivo tiene conteos inválidos.")
    mean = float(preprocessor["target_log1p_mean"])
    scale = float(preprocessor["target_log1p_scale"])
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Los parámetros de escala del objetivo no son válidos.")
    transformed[:, :, target_index] = (
        (np.log1p(raw[:, :, target_index]) - mean) / scale
    ).astype(np.float32)
    return transformed


def preparar_particiones_deepar(config: dict):
    """Carga las mismas ventanas train/val/test del MLP y añade calendario conocido."""
    parts = cargar_datos(config)
    if any(len(part[2]) == 0 for part in parts.values()):
        empty = [name for name, part in parts.items() if len(part[2]) == 0]
        raise RuntimeError(f"Particiones sin ventanas: {empty}.")

    history_features = list(config["history_features"])
    static_features = list(config.get("static_features", []))
    target = str(config.get("target", "pasajeros_origen"))
    if target not in history_features:
        raise ValueError(
            f"La variable objetivo '{target}' debe estar incluida en history_features "
            "para alimentar el decodificador autoregresivo."
        )

    route_ids = sorted(parts["train"][3]["ruta_id"].astype(str).unique())
    if not route_ids:
        raise ValueError("No hay rutas con ventanas de entrenamiento.")
    unknown_route_key = "__UNK__"
    if unknown_route_key in route_ids:
        raise ValueError(f"El identificador reservado {unknown_route_key!r} aparece en rutas reales.")
    route_map = {route_id: idx for idx, route_id in enumerate(route_ids)}
    # Una ruta sin historia de entrenamiento recibe un embedding OOV nulo,
    # en vez de provocar un índice fuera de rango o usar un vector aleatorio.
    route_map[unknown_route_key] = len(route_map)

    preprocessor = ajustar_preprocesador(parts["train"], history_features, static_features)
    window_size = int(config["window_size"])
    horizon = int(config["horizon"])
    calendar_features = list(config.get("calendar_features", DEFAULT_CALENDAR_FEATURES))

    datasets: dict[str, TensorDataset] = {}
    calendar_names: list[str] | None = None
    target_mean = float(preprocessor["target_log1p_mean"])
    target_scale = float(preprocessor["target_log1p_scale"])

    for name, part in parts.items():
        x_hist, x_static, y_raw, meta = part
        xh_scaled, xs_scaled, y_scaled = transformar_particion(
            part, preprocessor, history_features, static_features
        )
        # El canal objetivo del encoder usa la misma escala autoregresiva del decoder.
        target_idx = history_features.index(target)
        xh_scaled = estandarizar_historia_objetivo(
            xh_scaled, x_hist, target_idx, preprocessor
        )

        past_time, future_time, names = construir_matrices_calendario(
            meta,
            window_size=window_size,
            horizon=horizon,
            calendar_features=calendar_features,
            calendar_path=config.get("calendar_path", CALENDAR_PATH),
        )
        if calendar_names is None:
            calendar_names = names
        elif names != calendar_names:
            raise RuntimeError("El orden de covariables calendario cambió entre particiones.")

        route_idx = np.asarray(
            [route_map.get(str(route_id), route_map[unknown_route_key])
             for route_id in meta["ruta_id"]],
            dtype=np.int64,
        )
        y_raw = np.asarray(y_raw, dtype=np.float32)
        y_scaled = np.asarray(y_scaled, dtype=np.float32)
        if np.any(y_raw < 0) or not np.isfinite(y_raw).all():
            raise ValueError(f"La partición {name} tiene conteos objetivo negativos o no finitos.")
        if len(y_raw) != len(xh_scaled) or len(y_raw) != len(past_time):
            raise RuntimeError(f"Las matrices de la partición {name} no están alineadas.")

        sample_idx = np.arange(len(y_raw), dtype=np.int64)
        datasets[name] = TensorDataset(
            torch.from_numpy(xh_scaled.astype(np.float32)),
            torch.from_numpy(xs_scaled.astype(np.float32)),
            torch.from_numpy(y_raw),
            torch.from_numpy(y_scaled),
            torch.from_numpy(route_idx),
            torch.from_numpy(past_time),
            torch.from_numpy(future_time),
            torch.from_numpy(sample_idx),
        )

    return parts, route_map, preprocessor, datasets, calendar_names or []
