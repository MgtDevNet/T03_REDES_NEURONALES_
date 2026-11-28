"""Carga de series y partición temporal de ventanas para el MLP."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from ..features import construir_ventanas, particionar_ventanas, validar_serie

MODULE_DIR = Path(__file__).resolve().parents[2]
SERIES_PATH = MODULE_DIR / "data/processed/series_diarias.parquet"
ROUTES_PATH = MODULE_DIR / "data/processed/rutas.csv"


class VentanasDataset(Dataset):
    def __init__(self, x_hist, x_static, y, route_idx):
        self.x_hist = x_hist
        self.x_static = x_static
        self.y = y
        self.route_idx = route_idx

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x_hist[i], self.x_static[i], self.y[i], self.route_idx[i]


def _crear_indicadores_ausencia(df: pd.DataFrame, history_features: list[str]) -> pd.DataFrame:
    """Reconstruye indicadores desde los conteos de registros; nunca asume cero por defecto."""
    out = df.copy()
    equivalencias = {
        "dia_sin_registro_origen": "registros_origen",
        "dia_sin_registro_transito": "registros_transito",
    }
    for indicador, conteo in equivalencias.items():
        if indicador in history_features and indicador not in out.columns:
            if conteo not in out.columns:
                raise ValueError(
                    f"No se puede reconstruir '{indicador}': falta la columna '{conteo}'."
                )
            out[indicador] = out[conteo].fillna(0).eq(0).astype("int8")
    return out


def cargar_datos(config: dict) -> dict:
    """Carga la serie, crea ventanas y aplica los cortes temporales configurados."""
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Para leer series_diarias.parquet instale las dependencias de "
            "modulo1_demanda/requirements_mlp.txt."
        ) from exc

    history_features = list(config["history_features"])
    static_features = list(config.get("static_features", []))
    target = config.get("target", "pasajeros_origen")

    rutas = pd.read_csv(ROUTES_PATH, dtype={"ruta_id": str})
    route_ids_config = config.get("route_ids")
    if route_ids_config:
        route_ids_config = [str(r) for r in route_ids_config]
        ids_disponibles = set(rutas["ruta_id"].astype(str))
        no_encontradas = sorted(set(route_ids_config) - ids_disponibles)
        if no_encontradas:
            raise ValueError(f"Las rutas solicitadas no están en rutas.csv: {no_encontradas}")
        rutas = rutas[rutas["ruta_id"].astype(str).isin(route_ids_config)].copy()

    columnas_estaticas = [c for c in static_features if c in rutas.columns]
    faltan_estaticas = set(static_features) - set(columnas_estaticas)
    if faltan_estaticas:
        raise ValueError(f"Las variables estáticas no están en rutas.csv: {sorted(faltan_estaticas)}")

    columnas_rutas = ["ruta_id"] + columnas_estaticas
    df = pl.read_parquet(SERIES_PATH).to_pandas()
    df["ruta_id"] = df["ruta_id"].astype(str)
    if route_ids_config:
        df = df[df["ruta_id"].isin(route_ids_config)].copy()
    df = df.merge(rutas[columnas_rutas], on="ruta_id", how="left", validate="many_to_one")
    df = _crear_indicadores_ausencia(df, history_features)
    df = validar_serie(df, target=target)

    for nombre in static_features:
        if df[nombre].isna().any():
            mediana = rutas[nombre].median()
            if pd.isna(mediana):
                raise ValueError(f"No hay valores válidos para imputar la variable estática '{nombre}'.")
            df[nombre] = df[nombre].fillna(float(mediana))

    faltan_features = (set(history_features) | set(static_features)) - set(df.columns)
    if faltan_features:
        raise ValueError(f"Faltan variables configuradas en los datos: {sorted(faltan_features)}")

    temporal_split = config.get("temporal_split")
    if not temporal_split:
        raise ValueError("El YAML debe incluir la sección 'temporal_split'.")
    test_origins = [w["origin"] for w in temporal_split.get("test_windows", [])]

    x_hist, x_static, y, meta = construir_ventanas(
        df=df,
        window_size=int(config["window_size"]),
        horizon=int(config["horizon"]),
        history_features=history_features,
        target=target,
        static_features=static_features,
        stride=int(config.get("window_stride", 7)),
        origin_dates=test_origins,
    )

    particiones = particionar_ventanas(meta, temporal_split, int(config["horizon"]))
    resultado = {}
    for nombre, (mask, meta_particion) in particiones.items():
        # `mask` está calculada sobre meta y mantiene el orden de los arrays originales.
        resultado[nombre] = (
            x_hist[mask],
            x_static[mask],
            y[mask],
            meta_particion,
        )
    return resultado
