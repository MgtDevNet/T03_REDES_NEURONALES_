"""Exporta las tres ventanas del GLM ya entrenado, sin volver a ajustar el modelo.

Ejecutar desde la raíz del repositorio:
python -m modulo1_demanda.src.exportar_pronosticos_referencia
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .modelos_referencia import (
    CAT_FEATURES_GLOBAL,
    CUANTILES,
    MODEL_PATH,
    NUM_FEATURES,
    NUM_FEATURES_RUTA,
    PRONOSTICOS_TODAS_CSV,
    preparar_features_sin_fuga,
    asignar_particion_y_horizonte,
)


def _predecir_modelo_guardado(artefacto: dict, test_df: pd.DataFrame) -> np.ndarray:
    nombre = artefacto["nombre_modelo"]
    modelo = artefacto["modelo"]
    if nombre == "GLM_Poisson_General_Global":
        pred = modelo.predict(test_df[NUM_FEATURES + CAT_FEATURES_GLOBAL])
        return np.maximum(np.asarray(pred, dtype=float), 0.0)

    if nombre == "GLM_Poisson_Especifico_PorRuta":
        prep = modelo["preprocessor"]
        modelos_ruta = modelo["modelos_por_ruta"]
        features = NUM_FEATURES_RUTA + ["dia_semana_num", "mes"]
        x_test = prep.transform(test_df[features])
        pred = np.full(len(test_df), np.nan, dtype=float)
        for route_id, indices in test_df.groupby("ruta_id").indices.items():
            route_model = modelos_ruta.get(str(route_id))
            if route_model is None:
                raise ValueError(f"El artefacto GLM no contiene el modelo de la ruta {route_id}.")
            pred[indices] = np.maximum(route_model.predict(x_test[indices]), 0.0)
        if not np.isfinite(pred).all():
            raise ValueError("El artefacto GLM dejó predicciones sin calcular.")
        return pred

    raise ValueError(f"Tipo de modelo de referencia no reconocido: {nombre}")


def exportar() -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No existe el artefacto {MODEL_PATH}. Primero ejecute "
            "python -m modulo1_demanda.src.modelos_referencia"
        )
    artefacto = joblib.load(MODEL_PATH)
    df = asignar_particion_y_horizonte(preparar_features_sin_fuga())
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("No hay filas de prueba en las tres ventanas de referencia.")

    pred = _predecir_modelo_guardado(artefacto, test_df)
    pred_log = np.log1p(pred)
    route_mean = artefacto["ruta_media_train"]
    q1, q2 = artefacto["umbrales_tier"]
    means = test_df["ruta_id"].map(route_mean).fillna(q1).to_numpy(dtype=float)
    tiers = np.where(means <= q1, "baja", np.where(means <= q2, "media", "alta"))

    result = test_df[["ruta_id", "fecha", "ventana_test", "horizonte", "pasajeros_origen"]].copy()
    result["modelo"] = artefacto["nombre_modelo"]
    for q in CUANTILES:
        key = f"p{int(q * 100):02d}"
        offsets = np.asarray([artefacto["offsets_cuantiles"][tier][key] for tier in tiers])
        result[key] = np.maximum(np.expm1(np.clip(pred_log + offsets, 0.0, 12.0)), 0.0)
    result = result.rename(columns={"pasajeros_origen": "real"})
    result["ruta_id"] = result["ruta_id"].astype(str)
    result["fecha"] = pd.to_datetime(result["fecha"]).dt.strftime("%Y-%m-%d")
    result = result[
        ["ruta_id", "fecha", "ventana_test", "horizonte", "modelo",
         "p05", "p10", "p50", "p75", "p90", "p95", "real"]
    ].sort_values(["ruta_id", "ventana_test", "fecha"])
    PRONOSTICOS_TODAS_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(PRONOSTICOS_TODAS_CSV, index=False, encoding="utf-8")
    print(f"Modelo de referencia: {artefacto['nombre_modelo']}")
    print(f"Pronósticos exportados: {len(result)} filas")
    print(f"Ventanas: {sorted(result['ventana_test'].unique().tolist())}")
    print(f"Rutas: {result['ruta_id'].nunique()}")
    print(f"Archivo: {PRONOSTICOS_TODAS_CSV}")
    return result


if __name__ == "__main__":
    exportar()
