"""Recalcula MASE del MLP y del GLM sobre la intersección común.

Ejecutar desde la raíz del repositorio:
    python -m modulo1_demanda.src.mlp.recalcular_mase

Usa la misma construcción causal de features y el mismo denominador estacional lag_7
que el modelo de referencia. No reentrena modelos.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "modulo1_demanda"
RES = MOD / "results" / "mlp"
ENS = RES / "ensamble" / "pronosticos_ensamble_mlp_30_semillas.csv"
KEYS = ["ruta_id", "fecha", "ventana_test", "horizonte"]

def calcular_mase(y_true, y_pred, denominador: float) -> float:
    """MASE para vectores evaluados con el denominador estacional de train."""
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("y_true y y_pred deben tener la misma forma no vacía.")
    if not np.isfinite(denominador) or denominador <= 0:
        raise ValueError("El denominador MASE debe ser finito y positivo.")
    return float(np.mean(np.abs(y - pred)) / denominador)

def main() -> None:
    from ..modelos_referencia import preparar_features_sin_fuga, asignar_particion_y_horizonte
    features = preparar_features_sin_fuga()
    features = asignar_particion_y_horizonte(features)
    train = features[(features["split"] == "train") & (features["dia_sin_registro_origen"] == 0)].copy()
    train["err_naive"] = (train["pasajeros_origen"] - train["lag_7"]).abs()
    denom_global = float(train["err_naive"].mean())
    train["ruta_id"] = train["ruta_id"].astype(str)
    denom_route = train.groupby("ruta_id")["err_naive"].mean().to_dict()
    # Si una ruta no tiene escala estacional positiva, se informa fallback al denominador global.
    if not np.isfinite(denom_global) or denom_global <= 0:
        raise ValueError("El denominador global de MASE no es válido.")

    ens = pd.read_csv(ENS, dtype={"ruta_id": str})
    ens["fecha"] = pd.to_datetime(ens["fecha"]).dt.strftime("%Y-%m-%d")
    ens["ventana_test"] = ens["ventana_test"].astype(str)
    ens["horizonte"] = ens["horizonte"].astype(int)
    rows = []
    for model, col in [("MLP_ensamble", "ens_p50"), ("GLM", "glm_p50")]:
        err = (ens["real"].to_numpy(float) - ens[col].to_numpy(float))
        mae = float(np.mean(np.abs(err)))
        rows.append({"modelo": model, "n_observaciones": len(ens), "MAE": mae,
                     "denominador_MASE_global": denom_global, "MASE_global": calcular_mase(ens["real"], ens[col], denom_global)})

    for seed_file in sorted((RES / "pronosticos_semillas").glob("semilla_*.csv"),
                            key=lambda p: int(p.stem.split("_")[-1])):
        pred = pd.read_csv(seed_file, dtype={"ruta_id": str})
        pred["fecha"] = pd.to_datetime(pred["fecha"]).dt.strftime("%Y-%m-%d")
        pred["ventana_test"] = pred["ventana_test"].astype(str)
        pred["horizonte"] = pred["horizonte"].astype(int)
        paired = pred.merge(ens[KEYS + ["real"]], on=KEYS, how="inner", suffixes=("_mlp", "_common"), validate="one_to_one")
        if len(paired) != len(ens):
            raise ValueError(f"La semilla {seed_file.name} no coincide con la muestra común.")
        if not np.allclose(paired["real_mlp"], paired["real_common"], rtol=1e-7, atol=1e-6):
            raise ValueError(f"Los valores reales no coinciden en {seed_file.name}.")
        mae = float(np.mean(np.abs(paired["real_mlp"].to_numpy(float) - paired["p50"].to_numpy(float))))
        seed = int(pred["semilla"].iloc[0])
        rows.append({"modelo": "MLP_individual", "semilla": seed, "n_observaciones": len(paired),
                     "MAE": mae, "denominador_MASE_global": denom_global, "MASE_global": calcular_mase(paired["real_mlp"], paired["p50"], denom_global)})

    global_df = pd.DataFrame(rows)
    global_df.to_csv(RES / "mase_global_modelos_semillas.csv", index=False, encoding="utf-8")

    # MASE por ruta: denominador calculado con train de la misma ruta; si no existe, usa el global.
    route_rows = []
    ensemble = pd.read_csv(ENS, dtype={"ruta_id": str})
    for model, col in [("MLP_ensamble", "ens_p50"), ("GLM", "glm_p50")]:
        for rid, group in ensemble.groupby("ruta_id"):
            denom_ruta = float(denom_route.get(rid, np.nan))
            usa_global = not np.isfinite(denom_ruta) or denom_ruta <= 0
            denom = denom_global if usa_global else denom_ruta
            mae = float(np.mean(np.abs(group["real"].to_numpy(float) - group[col].to_numpy(float))))
            route_rows.append({"modelo": model, "ruta_id": rid, "n_observaciones": len(group),
                               "MAE": mae, "denominador_MASE_ruta": denom,
                               "tipo_denominador": "global_fallback" if usa_global else "ruta",
                               "MASE": calcular_mase(group["real"], group[col], denom)})
    for seed_file in sorted((RES / "pronosticos_semillas").glob("semilla_*.csv"),
                            key=lambda p: int(p.stem.split("_")[-1])):
        pred = pd.read_csv(seed_file, dtype={"ruta_id": str})
        seed = int(pred["semilla"].iloc[0])
        for rid, group in pred.groupby("ruta_id"):
            denom_ruta = float(denom_route.get(rid, np.nan))
            usa_global = not np.isfinite(denom_ruta) or denom_ruta <= 0
            denom = denom_global if usa_global else denom_ruta
            mae = float(np.mean(np.abs(group["real"].to_numpy(float) - group["p50"].to_numpy(float))))
            route_rows.append({"modelo": "MLP_individual", "semilla": seed, "ruta_id": rid,
                               "n_observaciones": len(group), "MAE": mae,
                               "denominador_MASE_ruta": denom,
                               "tipo_denominador": "global_fallback" if usa_global else "ruta",
                               "MASE": calcular_mase(group["real"], group["p50"], denom)})
    pd.DataFrame(route_rows).to_csv(RES / "mase_por_ruta_modelos.csv", index=False, encoding="utf-8")
    print(f"MASE recalculado con denominador global={denom_global:.6f}; resultados en {RES}")

if __name__ == "__main__":
    main()
