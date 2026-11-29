"""Comparación pareada del ensamble DeepAR con MLP y GLM.

Ejecutar después del entrenamiento final:
    python -m modulo1_demanda.src.deepar.comparar_deepar_glm_mlp
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import metricas_por_grupo, metricas_pronostico
from .train import KEYS, QUANTILE_COLUMNS, _calcular_denominadores_mase

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "modulo1_demanda"
DEFAULT_DEEPAR = MODULE_DIR / "results" / "deepar" / "pronosticos_ensamble_deepar_30_semillas.csv"
DEFAULT_REFERENCE = MODULE_DIR / "results" / "mlp" / "ensamble" / "pronosticos_ensamble_mlp_30_semillas.csv"


def _model_frame(df: pd.DataFrame, model: str, mapping: dict[str, str]) -> pd.DataFrame:
    columns = KEYS + ["real"] + list(mapping.values())
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas para {model}: {sorted(missing)}")
    output = df[columns].copy()
    output = output.rename(columns={old: new for new, old in mapping.items()})
    output["modelo"] = model
    return output


def _metric_table(
    data: pd.DataFrame,
    groups: list[str] | None,
    quantiles: list[float],
    mase_global: float,
) -> pd.DataFrame:
    if groups:
        output = metricas_por_grupo(data, groups, quantiles)
    else:
        output = pd.DataFrame([metricas_pronostico(data, quantiles)])
    output["MASE_global"] = output["MAE"] / float(mase_global)
    return output


def run(
    deepar_path: str | Path = DEFAULT_DEEPAR,
    reference_path: str | Path = DEFAULT_REFERENCE,
) -> dict[str, pd.DataFrame]:
    deepar_path = Path(deepar_path).expanduser().resolve()
    reference_path = Path(reference_path).expanduser().resolve()
    output_dir = MODULE_DIR / "results" / "deepar"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not deepar_path.is_file():
        raise FileNotFoundError(f"No se encontró el ensamble DeepAR: {deepar_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"No se encontró la comparación GLM–MLP: {reference_path}")

    deepar = pd.read_csv(deepar_path, dtype={"ruta_id": str, "fecha": str, "ventana_test": str})
    reference = pd.read_csv(reference_path, dtype={"ruta_id": str, "fecha": str, "ventana_test": str})
    reference_required = set(KEYS + ["real"] + [
        f"ens_{column}" for column in QUANTILE_COLUMNS
    ] + [f"glm_{column}" for column in QUANTILE_COLUMNS])
    missing = reference_required - set(reference.columns)
    if missing:
        raise ValueError(
            "El archivo de comparación MLP–GLM no tiene el esquema esperado: "
            f"{sorted(missing)}"
        )
    deepar_required = set(KEYS + ["real"] + QUANTILE_COLUMNS)
    missing = deepar_required - set(deepar.columns)
    if missing:
        raise ValueError(f"El CSV DeepAR no tiene las columnas requeridas: {sorted(missing)}")

    reference = reference.sort_values(KEYS).reset_index(drop=True)
    deepar = deepar.sort_values(KEYS).reset_index(drop=True)
    if len(reference) != len(deepar) or not reference[KEYS].equals(deepar[KEYS]):
        ref_keys = reference[KEYS].drop_duplicates()
        deep_keys = deepar[KEYS].drop_duplicates()
        missing_deepar = ref_keys.merge(deep_keys, on=KEYS, how="left", indicator=True)
        missing_deepar = missing_deepar.loc[missing_deepar["_merge"] == "left_only", KEYS]
        missing_reference = deep_keys.merge(ref_keys, on=KEYS, how="left", indicator=True)
        missing_reference = missing_reference.loc[missing_reference["_merge"] == "left_only", KEYS]
        raise ValueError(
            "Los modelos no comparten exactamente las claves de evaluación. "
            f"Solo en GLM/MLP: {len(missing_deepar)}; solo en DeepAR: {len(missing_reference)}. "
            "Revise ruta, fecha, ventana y horizonte."
        )
    if not np.allclose(
        reference["real"].to_numpy(float), deepar["real"].to_numpy(float),
        rtol=1e-7, atol=1e-6,
    ):
        raise ValueError("Los valores reales no coinciden entre la comparación GLM–MLP y DeepAR.")

    qmap = {column: column for column in QUANTILE_COLUMNS}
    frames = [
        _model_frame(reference, "MLP_ensamble_30_semillas", {
            column: f"ens_{column}" for column in QUANTILE_COLUMNS
        }),
        _model_frame(reference, "GLM_Poisson_especifico", {
            column: f"glm_{column}" for column in QUANTILE_COLUMNS
        }),
        _model_frame(deepar, "DeepAR_ensamble", qmap),
    ]
    all_predictions = pd.concat(frames, ignore_index=True)
    all_predictions.to_csv(
        output_dir / "pronosticos_comparacion_glm_mlp_deepar.csv",
        index=False, encoding="utf-8",
    )

    mase_global, mase_by_route = _calcular_denominadores_mase()
    quantiles = [0.05, 0.10, 0.50, 0.75, 0.90, 0.95]
    global_rows = []
    window_tables = []
    horizon_tables = []
    window_horizon_tables = []
    route_tables = []

    for model, model_df in all_predictions.groupby("modelo", sort=False):
        metrics = metricas_pronostico(model_df, quantiles)
        metrics.update({
            "modelo": model,
            "MASE_global": metrics["MAE"] / mase_global,
            "denominador_MASE_global": mase_global,
        })
        global_rows.append(metrics)

        for groups, target_list in [
            (["ventana_test"], window_tables),
            (["horizonte"], horizon_tables),
            (["ventana_test", "horizonte"], window_horizon_tables),
        ]:
            table = _metric_table(model_df, groups, quantiles, mase_global)
            table.insert(0, "modelo", model)
            target_list.append(table)

        route = metricas_por_grupo(model_df, ["ruta_id"], quantiles)
        route["modelo"] = model
        route["denominador_MASE"] = route["ruta_id"].map(mase_by_route)
        invalid = ~np.isfinite(route["denominador_MASE"]) | (route["denominador_MASE"] <= 0)
        route.loc[invalid, "denominador_MASE"] = mase_global
        route["tipo_denominador_MASE"] = np.where(invalid, "global_fallback", "ruta")
        route["MASE"] = route["MAE"] / route["denominador_MASE"]
        route_tables.append(route)

    outputs = {
        "global": pd.DataFrame(global_rows),
        "ventana": pd.concat(window_tables, ignore_index=True),
        "horizonte": pd.concat(horizon_tables, ignore_index=True),
        "ventana_horizonte": pd.concat(window_horizon_tables, ignore_index=True),
        "ruta": pd.concat(route_tables, ignore_index=True),
    }
    filenames = {
        "global": "comparacion_glm_mlp_deepar_global.csv",
        "ventana": "comparacion_glm_mlp_deepar_por_ventana.csv",
        "horizonte": "comparacion_glm_mlp_deepar_por_horizonte.csv",
        "ventana_horizonte": "comparacion_glm_mlp_deepar_por_ventana_horizonte.csv",
        "ruta": "comparacion_glm_mlp_deepar_por_ruta.csv",
    }
    for key, frame in outputs.items():
        frame.to_csv(output_dir / filenames[key], index=False, encoding="utf-8")

    print("Comparación pareada completa.")
    print(f"Observaciones comunes por modelo: {len(reference):,}")
    print(outputs["global"].to_string(index=False))
    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compara los ensambles GLM, MLP y DeepAR.")
    parser.add_argument("--deepar", default=str(DEFAULT_DEEPAR), help="CSV del ensamble DeepAR.")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="CSV pareado GLM–MLP.")
    args = parser.parse_args(argv)
    run(args.deepar, args.reference)


if __name__ == "__main__":
    main()
