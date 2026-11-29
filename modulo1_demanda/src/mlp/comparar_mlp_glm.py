"""Compara el MLP con el GLM ganador sobre las mismas rutas/fechas/horizontes.

Antes de ejecutar, actualice la exportacion completa del modelo de referencia:
python -m modulo1_demanda.src.modelos_referencia

Luego:
python -m modulo1_demanda.src.mlp.comparar_mlp_glm --mlp-results-dir modulo1_demanda/results/mlp
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import metricas_pronostico

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "modulo1_demanda"
KEYS = ["ruta_id", "fecha", "ventana_test", "horizonte"]
QUANTILE_COLUMNS = ["p05", "p10", "p50", "p75", "p90", "p95"]
QUANTILES = [0.05, 0.10, 0.50, 0.75, 0.90, 0.95]


def _normalizar_claves(df: pd.DataFrame, source: str) -> pd.DataFrame:
    faltan = set(KEYS) - set(df.columns)
    if faltan:
        raise ValueError(f"En {source} faltan claves de comparación: {sorted(faltan)}")
    out = df.copy()
    out["ruta_id"] = out["ruta_id"].astype(str)
    out["fecha"] = pd.to_datetime(out["fecha"], errors="raise").dt.strftime("%Y-%m-%d")
    out["ventana_test"] = out["ventana_test"].astype(str)
    out["horizonte"] = pd.to_numeric(out["horizonte"], errors="raise").astype(int)
    if out.duplicated(KEYS).any():
        raise ValueError(f"{source} contiene duplicados para ruta-fecha-ventana-horizonte.")
    return out


def _a_marco_metricas(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    cols = {"real": f"real_{suffix}"}
    cols.update({name: f"{name}_{suffix}" for name in QUANTILE_COLUMNS})
    out = pd.DataFrame({new: df[old].to_numpy() for new, old in cols.items()})
    return out


def _calcular_segmentos(merged: pd.DataFrame, seed: int, glm_name: str) -> list[dict]:
    work = merged.copy()
    work["tramo_horizonte"] = pd.cut(
        work["horizonte"], bins=[0, 7, 14, 30],
        labels=["dias_1_7", "dias_8_14", "dias_15_30"], include_lowest=True,
    ).astype(str)
    segmentos = [("global", "todos", work)]
    for col, label in [("ventana_test", "ventana"), ("ruta_id", "ruta"),
                       ("tramo_horizonte", "tramo_horizonte")]:
        for value, group in work.groupby(col, dropna=False, sort=True):
            segmentos.append((label, str(value), group))

    rows = []
    for dimension, value, group in segmentos:
        for model, suffix in [("MLP", "mlp"), (glm_name, "glm")]:
            metrics_frame = _a_marco_metricas(group, suffix)
            metric_values = metricas_pronostico(metrics_frame, QUANTILES)
            rows.append({
                "semilla": seed,
                "modelo": model,
                "dimension": dimension,
                "segmento": value,
                **metric_values,
            })
    return rows


def _resolver_ruta_proyecto(path: str | Path, *, must_exist: bool = True) -> Path:
    """Resuelve rutas relativas tanto desde el CWD como desde la raíz del repo."""
    requested = Path(path).expanduser()
    if requested.is_absolute():
        candidates = [requested]
    else:
        candidates = [Path.cwd() / requested, ROOT / requested, MODULE_DIR / requested]

    visited: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)
        if resolved.exists():
            return resolved

    if not must_exist:
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.parent.exists():
                return resolved
        return candidates[0].resolve()

    searched = "\n".join(str(candidate) for candidate in visited)
    raise FileNotFoundError(f"No se encontró {path!s}. Rutas revisadas:\n{searched}")


def comparar(mlp_results_dir: Path, reference_file: Path, output_dir: Path) -> None:
    mlp_results_dir = _resolver_ruta_proyecto(mlp_results_dir)
    reference_file = _resolver_ruta_proyecto(reference_file)
    output_dir = _resolver_ruta_proyecto(output_dir, must_exist=False)
    if not reference_file.exists():
        raise FileNotFoundError(
            f"No existe {reference_file}. Primero ejecute: "
            "python -m modulo1_demanda.src.modelos_referencia"
        )
    pred_dir = mlp_results_dir / "pronosticos_semillas"
    files = sorted(pred_dir.glob("semilla_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        raise FileNotFoundError(
            f"No hay archivos semilla_*.csv en {pred_dir}. Ejecute primero el entrenamiento MLP."
        )

    reference = pd.read_csv(reference_file, dtype={"ruta_id": str})
    reference = _normalizar_claves(reference, "pronosticos_todas_ventanas.csv")
    missing_ref = {"real", *QUANTILE_COLUMNS} - set(reference.columns)
    if missing_ref:
        raise ValueError(f"La exportación GLM no contiene las columnas requeridas: {sorted(missing_ref)}")
    glm_name = str(reference["modelo"].iloc[0]) if "modelo" in reference and len(reference) else "GLM_referencia"
    reference = reference[KEYS + ["real"] + QUANTILE_COLUMNS].copy()

    paired_rows = []
    segment_rows = []
    common_keys_reference = None
    common_counts = []
    for file in files:
        seed_df = pd.read_csv(file, dtype={"ruta_id": str})
        seed_df = _normalizar_claves(seed_df, file.name)
        if "semilla" not in seed_df:
            raise ValueError(f"El archivo {file.name} no incluye la columna semilla.")
        seed_values = seed_df["semilla"].unique()
        if len(seed_values) != 1:
            raise ValueError(f"El archivo {file.name} contiene más de una semilla.")
        seed = int(seed_values[0])
        missing_mlp = {"real", *QUANTILE_COLUMNS} - set(seed_df.columns)
        if missing_mlp:
            raise ValueError(f"El archivo {file.name} no contiene: {sorted(missing_mlp)}")

        merged = seed_df.merge(
            reference, on=KEYS, how="inner", suffixes=("_mlp", "_glm"), validate="one_to_one"
        )
        if merged.empty:
            raise ValueError(f"La semilla {seed} no comparte observaciones con el GLM.")
        if not np.allclose(
            merged["real_mlp"].to_numpy(dtype=float),
            merged["real_glm"].to_numpy(dtype=float),
            rtol=1e-7, atol=1e-6,
        ):
            raise ValueError("MLP y GLM tienen valores reales distintos para las mismas claves.")

        keys = merged[KEYS].sort_values(KEYS).reset_index(drop=True)
        if common_keys_reference is None:
            common_keys_reference = keys
        elif not keys.equals(common_keys_reference):
            raise ValueError(
                "Las semillas no contienen exactamente las mismas observaciones de prueba; "
                "no se puede resumir estabilidad sobre una muestra común."
            )

        # Las métricas se calculan sobre la misma intersección ruta-fecha-ventana-horizonte.
        metrics_mlp = metricas_pronostico(_a_marco_metricas(merged, "mlp"), QUANTILES)
        metrics_glm = metricas_pronostico(_a_marco_metricas(merged, "glm"), QUANTILES)
        row = {"semilla": seed, "n_observaciones_comunes": len(merged), "modelo_glm": glm_name}
        for metric, value in metrics_mlp.items():
            row[f"{metric}_MLP"] = value
        for metric, value in metrics_glm.items():
            row[f"{metric}_GLM"] = value
        for metric in ["MAE", "RMSE", "Pinball_P05", "Pinball_P10", "Pinball_P50",
                       "Pinball_P75", "Pinball_P90", "Pinball_P95"]:
            row[f"Delta_{metric}_MLP_menos_GLM"] = row[f"{metric}_MLP"] - row[f"{metric}_GLM"]
        paired_rows.append(row)
        segment_rows.extend(_calcular_segmentos(merged, seed, glm_name))
        common_counts.append({"semilla": seed, "filas_mlp": len(seed_df), "filas_glm": len(reference),
                              "filas_comunes": len(merged), "filas_mlp_sin_par": len(seed_df) - len(merged)})

    paired = pd.DataFrame(paired_rows).sort_values("semilla")
    output_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output_dir / "comparacion_pareada_semillas.csv", index=False, encoding="utf-8")
    pd.DataFrame(common_counts).to_csv(output_dir / "muestra_comparacion.csv", index=False, encoding="utf-8")
    common_keys_reference.to_csv(output_dir / "claves_comunes_comparacion.csv", index=False, encoding="utf-8")

    metric_names = [c[:-4] for c in paired.columns if c.endswith("_MLP") and c[:-4] in {
        "MAE", "RMSE", "Pinball_P05", "Pinball_P10", "Pinball_P50", "Pinball_P75",
        "Pinball_P90", "Pinball_P95", "Cobertura_IC80_pct", "Anchura_IC80",
        "Cobertura_IC90_pct", "Anchura_IC90",
    }]
    summary_rows = []
    for model, suffix in [("MLP", "MLP"), (glm_name, "GLM")]:
        for metric in metric_names:
            values = paired[f"{metric}_{suffix}"].to_numpy(dtype=float)
            summary_rows.append({
                "modelo": model,
                "metrica": metric,
                "media_entre_semillas": float(np.mean(values)),
                "desviacion_entre_semillas": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "minimo": float(np.min(values)),
                "maximo": float(np.max(values)),
                "n_semillas": int(len(values)) if model == "MLP" else 1,
            })
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "comparacion_resumen.csv", index=False, encoding="utf-8"
    )

    segments = pd.DataFrame(segment_rows)
    segment_metrics = [c for c in segments.select_dtypes(include=[np.number]).columns
                       if c not in {"semilla", "n_observaciones"}]
    grouped = segments.groupby(["modelo", "dimension", "segmento"], dropna=False)[segment_metrics]
    segment_summary = grouped.agg(["mean", "std"]).reset_index()
    segment_summary.columns = [
        "_".join(str(part) for part in col if part).rstrip("_") if isinstance(col, tuple) else col
        for col in segment_summary.columns
    ]
    segment_summary.to_csv(
        output_dir / "comparacion_por_segmento.csv", index=False, encoding="utf-8"
    )
    print(f"Comparación terminada sobre {len(common_keys_reference)} observaciones comunes.")
    print(f"Pronósticos MLP comparados: {len(files)} semillas.")
    print(f"Archivos de comparación guardados en: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mlp-results-dir", default="modulo1_demanda/results/mlp",
        help="Carpeta de resultados MLP con pronosticos_semillas/.",
    )
    parser.add_argument(
        "--reference-file", default="modulo1_demanda/results/pronosticos_todas_ventanas.csv",
        help="Exportación del GLM ganador para las tres ventanas.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Destino de resultados; por defecto coincide con mlp-results-dir.",
    )
    args = parser.parse_args()
    mlp_results_dir = Path(args.mlp_results_dir)
    reference_file = Path(args.reference_file)
    output_dir = Path(args.output_dir) if args.output_dir else mlp_results_dir
    comparar(mlp_results_dir, reference_file, output_dir)


if __name__ == "__main__":
    main()
