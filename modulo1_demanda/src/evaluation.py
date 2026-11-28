"""Métricas comunes para pronósticos puntuales y probabilísticos."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pinball(y, qpred, q):
    error = np.asarray(y, dtype=float) - np.asarray(qpred, dtype=float)
    return np.maximum(q * error, (q - 1.0) * error)


def metricas(y, pred, cuantiles, niveles):
    """Interfaz compacta conservada para los módulos existentes."""
    y = np.asarray(y, dtype=float).reshape(-1)
    p = np.asarray(pred, dtype=float).reshape(-1)
    out = {"MAE": float(np.mean(np.abs(y - p))), "RMSE": float(np.sqrt(np.mean((y - p) ** 2)))}
    qpred = np.asarray(cuantiles, dtype=float)
    for i, q in enumerate(niveles):
        out[f"Pinball_P{int(q * 100):02d}"] = float(
            np.mean(pinball(y, qpred[:, i, :].reshape(-1), q))
        )
    return out


def resumen_por_grupo(df, group, y_col="real", pred_col="p50"):
    filas = []
    for key, group_df in df.groupby(group, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group if isinstance(group, list) else [group], keys))
        y = group_df[y_col].to_numpy(dtype=float)
        pred = group_df[pred_col].to_numpy(dtype=float)
        row.update({"MAE": float(np.mean(np.abs(y - pred))),
                    "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))), "n": len(group_df)})
        filas.append(row)
    return pd.DataFrame(filas)


def metricas_pronostico(df: pd.DataFrame, niveles: list[float]) -> dict[str, float]:
    """Calcula métricas en pasajeros, incluyendo pérdida y cobertura de cuantiles."""
    if df.empty:
        raise ValueError("No se pueden calcular métricas sobre una tabla vacía.")
    y = df["real"].to_numpy(dtype=float)
    p50 = df["p50"].to_numpy(dtype=float)
    out = {
        "n_observaciones": int(len(df)),
        "MAE": float(np.mean(np.abs(y - p50))),
        "RMSE": float(np.sqrt(np.mean((y - p50) ** 2))),
    }
    for q in niveles:
        col = f"p{int(round(q * 100)):02d}"
        if col not in df:
            raise ValueError(f"Falta la columna de pronóstico {col}.")
        out[f"Pinball_P{int(round(q * 100)):02d}"] = float(
            np.mean(pinball(y, df[col].to_numpy(dtype=float), q))
        )
    if {"p10", "p90"}.issubset(df.columns):
        out["Cobertura_IC80_pct"] = float(
            np.mean((y >= df["p10"].to_numpy()) & (y <= df["p90"].to_numpy())) * 100
        )
        out["Anchura_IC80"] = float(np.mean(df["p90"].to_numpy() - df["p10"].to_numpy()))
    if {"p05", "p95"}.issubset(df.columns):
        out["Cobertura_IC90_pct"] = float(
            np.mean((y >= df["p05"].to_numpy()) & (y <= df["p95"].to_numpy())) * 100
        )
        out["Anchura_IC90"] = float(np.mean(df["p95"].to_numpy() - df["p05"].to_numpy()))
    return out


def metricas_por_grupo(df: pd.DataFrame, grupos: list[str], niveles: list[float]) -> pd.DataFrame:
    filas = []
    for claves, sub in df.groupby(grupos, dropna=False, sort=True):
        if not isinstance(claves, tuple):
            claves = (claves,)
        fila = dict(zip(grupos, claves))
        fila.update(metricas_pronostico(sub, niveles))
        filas.append(fila)
    return pd.DataFrame(filas)
