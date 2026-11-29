"""Consolida los pronósticos de las 30 semillas MLP y compara con GLM.

Ejecutar desde la raíz del repositorio:
    python -m modulo1_demanda.src.mlp.consolidar_ensamble

No entrena modelos. Valida claves, reales, duplicados y monotonía de cuantiles.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "modulo1_demanda"
RESULTS = MOD / "results"
MLP = RESULTS / "mlp"
SEEDS_DIR = MLP / "pronosticos_semillas"
GLM_FILE = RESULTS / "pronosticos_todas_ventanas.csv"
OUT_DIR = MLP / "ensamble"
KEYS = ["ruta_id", "fecha", "ventana_test", "horizonte"]
QUANTILES = ["p05", "p10", "p50", "p75", "p90", "p95"]
METRICAS = ["MAE", "RMSE", *[f"Pinball_{q.upper()}" for q in QUANTILES],
            "Cobertura_IC80_pct", "Anchura_IC80", "Cobertura_IC90_pct", "Anchura_IC90"]


def normalizar_claves(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ruta_id"] = out["ruta_id"].astype(str)
    out["fecha"] = pd.to_datetime(out["fecha"]).dt.strftime("%Y-%m-%d")
    out["ventana_test"] = out["ventana_test"].astype(str)
    out["horizonte"] = pd.to_numeric(out["horizonte"], errors="raise").astype(int)
    if out.duplicated(KEYS).any():
        ejemplos = out.loc[out.duplicated(KEYS, keep=False), KEYS].head().to_dict("records")
        raise ValueError(f"Claves duplicadas: {ejemplos}")
    return out


def metricas(y: np.ndarray, predicciones: dict[str, np.ndarray]) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    out: dict[str, float] = {}
    for model, values in predicciones.items():
        err = y - np.asarray(values["p50"], dtype=float)
        out[f"{model}_MAE"] = float(np.mean(np.abs(err)))
        out[f"{model}_RMSE"] = float(np.sqrt(np.mean(err**2)))
        for q_name, q in zip(QUANTILES, [0.05, 0.10, 0.50, 0.75, 0.90, 0.95]):
            e = y - np.asarray(values[q_name], dtype=float)
            out[f"{model}_Pinball_{q_name.upper()}"] = float(np.mean(np.maximum(q * e, (q - 1) * e)))
        lo80, hi80 = np.asarray(values["p10"]), np.asarray(values["p90"])
        lo90, hi90 = np.asarray(values["p05"]), np.asarray(values["p95"])
        out[f"{model}_Cobertura_IC80_pct"] = float(np.mean((y >= lo80) & (y <= hi80)) * 100)
        out[f"{model}_Anchura_IC80"] = float(np.mean(hi80 - lo80))
        out[f"{model}_Cobertura_IC90_pct"] = float(np.mean((y >= lo90) & (y <= hi90)) * 100)
        out[f"{model}_Anchura_IC90"] = float(np.mean(hi90 - lo90))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_files = sorted(SEEDS_DIR.glob("semilla_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(seed_files) != 30:
        raise ValueError(f"Se esperaban 30 archivos de semilla y se encontraron {len(seed_files)}.")

    frames: list[pd.DataFrame] = []
    seed_audit = []
    seed_metrics = []
    reference_keys = None
    reference_actual = None
    for path in seed_files:
        seed = int(path.stem.split("_")[-1])
        df = normalizar_claves(pd.read_csv(path, dtype={"ruta_id": str}))
        required = set(KEYS + ["real", "semilla", *QUANTILES])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path.name}: faltan columnas {sorted(missing)}")
        if not (pd.to_numeric(df["semilla"], errors="raise").astype(int) == seed).all():
            raise ValueError(f"El identificador de semilla no coincide con {path.name}.")
        ordered = df.sort_values(KEYS).reset_index(drop=True)
        if reference_keys is None:
            reference_keys = ordered[KEYS].copy()
            reference_actual = ordered["real"].to_numpy(float)
        else:
            if not ordered[KEYS].equals(reference_keys):
                raise ValueError(f"El conjunto de claves de {path.name} difiere de las otras semillas.")
            if not np.allclose(ordered["real"].to_numpy(float), reference_actual, rtol=1e-7, atol=1e-6):
                raise ValueError(f"Los valores reales de {path.name} difieren entre semillas.")
        for i in range(len(QUANTILES) - 1):
            if (ordered[QUANTILES[i]].to_numpy() > ordered[QUANTILES[i + 1]].to_numpy() + 1e-8).any():
                raise ValueError(f"Cruce de cuantiles en {path.name}.")
        frames.append(ordered[KEYS + ["real", *QUANTILES]].assign(semilla=seed))

        y = ordered["real"].to_numpy(float)
        pred = {q: ordered[q].to_numpy(float) for q in QUANTILES}
        m = metricas(y, {"modelo": pred})
        seed_metrics.append({"seed": seed, "n": len(ordered), **{k.replace("modelo_", ""): v for k, v in m.items()}})
        seed_audit.append({"seed": seed, "rows_file": len(ordered), "rows_common": len(ordered),
                           "rows_mlp_without_glm": 0, "n_routes_file": ordered["ruta_id"].nunique(),
                           "n_routes_common": ordered["ruta_id"].nunique()})

    all_seeds = pd.concat(frames, ignore_index=True)
    mean_predictions = all_seeds.groupby(KEYS, as_index=False)[QUANTILES + ["real"]].mean()
    mean_predictions = normalizar_claves(mean_predictions)
    for i in range(len(QUANTILES) - 1):
        if (mean_predictions[QUANTILES[i]].to_numpy() > mean_predictions[QUANTILES[i + 1]].to_numpy() + 1e-8).any():
            raise AssertionError("El promedio de cuantiles no preservó su orden.")

    glm = normalizar_claves(pd.read_csv(GLM_FILE, dtype={"ruta_id": str}))
    glm = glm[[*KEYS, "real", *QUANTILES]]
    common = mean_predictions.merge(glm, on=KEYS, how="inner", suffixes=("_mlp", "_glm"), validate="one_to_one")
    if common.empty:
        raise ValueError("La intersección MLP–GLM quedó vacía.")
    if len(common) != len(mean_predictions):
        raise ValueError("Hay predicciones MLP sin contraparte GLM; revisar muestra pareada.")
    if not np.allclose(common["real_mlp"], common["real_glm"], rtol=1e-7, atol=1e-6):
        raise ValueError("Los valores observados MLP y GLM no coinciden.")

    ens_data = {q: common[f"{q}_mlp"].to_numpy(float) for q in QUANTILES}
    glm_data = {q: common[f"{q}_glm"].to_numpy(float) for q in QUANTILES}
    y = common["real_mlp"].to_numpy(float)
    global_metrics = []
    seed_summary = pd.read_csv(MLP / "metricas_semillas.csv")
    for model_name, col in [("MLP_promedio_metricas_30_semillas", None),
                            ("MLP_ensamble", "ens"), ("GLM", "glm")]:
        if col is None:
            vals = seed_summary[METRICAS].mean(numeric_only=True).to_dict()
        else:
            calc = metricas(y, {col: ens_data if col == "ens" else glm_data})
            vals = {met: calc[f"{col}_{met}"] for met in METRICAS}
        for met in METRICAS:
            global_metrics.append({"modelo": model_name, "metrica": met, "valor": float(vals[met])})

    pred_export = common[KEYS + ["real_mlp"]].rename(columns={"real_mlp": "real"}).copy()
    for q in QUANTILES:
        pred_export[f"ens_{q}"] = common[f"{q}_mlp"]
        pred_export[f"glm_{q}"] = common[f"{q}_glm"]
    pred_export.to_csv(OUT_DIR / "pronosticos_ensamble_mlp_30_semillas.csv", index=False, encoding="utf-8")
    app_table = pred_export[["ruta_id", "fecha", "ens_p50", "ens_p75", "ens_p90", "ens_p95", "real", "ventana_test", "horizonte", "ens_p05", "ens_p10"]].copy()
    app_table.insert(2, "modelo", "MLP_ensamble_30_semillas")
    app_table = app_table.rename(columns={f"ens_{q}": q for q in QUANTILES})
    app_table.to_csv(MLP / "pronosticos_30d_mlp_ensamble.csv", index=False, encoding="utf-8")

    pd.DataFrame(global_metrics).to_csv(OUT_DIR / "metricas_globales_ensamble.csv", index=False, encoding="utf-8")
    seed_mae = seed_summary["MAE"]
    seed_rmse = seed_summary["RMSE"]
    final_comparison = pd.DataFrame([
        {"modelo": "GLM Poisson específico por ruta", "estrategia": "modelo de referencia",
         "MAE": float(np.mean(np.abs(y - glm_data["p50"]))),
         "RMSE": float(np.sqrt(np.mean((y - glm_data["p50"])**2))),
         "MAE_sd_entre_corridas": 0.0, "RMSE_sd_entre_corridas": 0.0,
         "n_observaciones": len(y), "n_semillas": 1},
        {"modelo": "MLP global con rezagos", "estrategia": "media de las métricas de 30 semillas",
         "MAE": float(seed_mae.mean()), "RMSE": float(seed_rmse.mean()),
         "MAE_sd_entre_corridas": float(seed_mae.std(ddof=1)), "RMSE_sd_entre_corridas": float(seed_rmse.std(ddof=1)),
         "n_observaciones": len(y), "n_semillas": 30},
        {"modelo": "MLP global con rezagos", "estrategia": "ensamble: promedio de cuantiles de 30 semillas",
         "MAE": float(np.mean(np.abs(y - ens_data["p50"]))), "RMSE": float(np.sqrt(np.mean((y - ens_data["p50"])**2))),
         "MAE_sd_entre_corridas": np.nan, "RMSE_sd_entre_corridas": np.nan,
         "n_observaciones": len(y), "n_semillas": 30},
    ])
    final_comparison.to_csv(MLP / "comparacion_final_glm_mlp.csv", index=False, encoding="utf-8")
    seed_metric_df = pd.DataFrame(seed_metrics).rename(columns={"seed": "seed"})
    seed_metric_df.to_csv(OUT_DIR / "metricas_individuales_30_semillas.csv", index=False, encoding="utf-8")
    pd.DataFrame(seed_audit).to_csv(OUT_DIR / "auditoria_archivos_semillas.csv", index=False, encoding="utf-8")

    by_route = []
    common_route = pd.DataFrame({"ruta_id": common["ruta_id"], "real": y,
        "p50_ens": ens_data["p50"], "p50_glm": glm_data["p50"]})
    for rid, group in common_route.groupby("ruta_id"):
        by_route.append({"ruta_id": rid, "n": len(group),
                         "MAE_ens": np.mean(np.abs(group.real - group.p50_ens)),
                         "MAE_GLM": np.mean(np.abs(group.real - group.p50_glm)),
                         "RMSE_ens": np.sqrt(np.mean((group.real - group.p50_ens)**2)),
                         "RMSE_GLM": np.sqrt(np.mean((group.real - group.p50_glm)**2))})
    pd.DataFrame(by_route).to_csv(OUT_DIR / "metricas_por_ruta_ensamble_vs_glm.csv", index=False, encoding="utf-8")

    segment_rows = []
    segment_specs = [("ventana_test", w) for w in sorted(common["ventana_test"].unique())]
    h = common["horizonte"].astype(int)
    common = common.assign(tramo_horizonte=np.select([h.between(1, 7), h.between(8, 14), h.between(15, 30)],
                                                        ["dias_1_7", "dias_8_14", "dias_15_30"], default="otro"))
    segment_specs += [("tramo_horizonte", s) for s in ["dias_1_7", "dias_8_14", "dias_15_30"]]
    for dimension, segment in segment_specs:
        mask = common[dimension].eq(segment)
        subset = common.loc[mask]
        ysub = subset["real_mlp"].to_numpy(float)
        ens_sub = {q: subset[f"{q}_mlp"].to_numpy(float) for q in QUANTILES}
        glm_sub = {q: subset[f"{q}_glm"].to_numpy(float) for q in QUANTILES}
        ens_m = metricas(ysub, {"m": ens_sub})
        glm_m = metricas(ysub, {"g": glm_sub})
        seed_subset_metrics = []
        for frame in frames:
            seed = int(frame["semilla"].iloc[0])
            # Filtra el archivo de esta semilla a las claves del segmento.
            sf = frame.merge(subset[KEYS], on=KEYS, how="inner", validate="one_to_one")
            seed_y = sf["real"].to_numpy(float)
            seed_q = {q: sf[q].to_numpy(float) for q in QUANTILES}
            seed_subset_metrics.append(metricas(seed_y, {"s": seed_q}))
        for met in METRICAS:
            sv = [m[f"s_{met}"] for m in seed_subset_metrics]
            segment_rows.append({"dimension": dimension, "segmento": segment, "metrica": met,
                                 "MLP_semillas_media": float(np.mean(sv)),
                                 "MLP_semillas_sd": float(np.std(sv, ddof=1)),
                                 "MLP_ensamble": ens_m[f"m_{met}"], "GLM": glm_m[f"g_{met}"]})
    pd.DataFrame(segment_rows).to_csv(OUT_DIR / "metricas_por_ventana_y_horizonte.csv", index=False, encoding="utf-8")

    horizon_rows = []
    for dim, col in [("ventana_test", "ventana_test"), ("horizonte_dia", "horizonte")]:
        for segment, group in common.groupby(col):
            met = metricas(group["real_mlp"].to_numpy(float), {
                "mlp": {q: group[f"{q}_mlp"].to_numpy(float) for q in QUANTILES},
                "glm": {q: group[f"{q}_glm"].to_numpy(float) for q in QUANTILES}})
            horizon_rows.append({"dimension": dim, "segmento": segment, "n": len(group),
                                 "MAE_MLP_ensamble": met["mlp_MAE"], "RMSE_MLP_ensamble": met["mlp_RMSE"],
                                 "MAE_GLM": met["glm_MAE"], "RMSE_GLM": met["glm_RMSE"]})
    pd.DataFrame(horizon_rows).to_csv(MLP / "ensamble_vs_glm_por_ventana_horizonte.csv", index=False, encoding="utf-8")

    probabilistic = []
    for name, data in [("MLP_ensamble", ens_data), ("GLM", glm_data)]:
        m = metricas(y, {"x": data})
        probabilistic.append({"modelo": name, "n_observaciones": len(y), **{k: m[f"x_{k}"] for k in METRICAS if k not in ("MAE", "RMSE")}})
    pd.DataFrame(probabilistic).to_csv(MLP / "metricas_probabilisticas_ensamble_vs_glm.csv", index=False, encoding="utf-8")

    individual = pd.DataFrame(seed_metrics)
    summary_rows = []
    for met in METRICAS:
        summary_rows.append({"metrica": met, "media": individual[met].mean(),
                             "desviacion_estandar": individual[met].std(ddof=1),
                             "minimo": individual.loc[individual[met].idxmin(), met],
                             "semilla_minimo": int(individual.loc[individual[met].idxmin(), "seed"]),
                             "maximo": individual.loc[individual[met].idxmax(), met],
                             "semilla_maximo": int(individual.loc[individual[met].idxmax(), "seed"])})
    pd.DataFrame(summary_rows).to_csv(MLP / "metricas_30_semillas_media_sd_min_max.csv", index=False, encoding="utf-8")

    wins = int((pd.DataFrame(by_route)["MAE_ens"] < pd.DataFrame(by_route)["MAE_GLM"]).sum())
    summary = {"n_semillas": len(seed_files), "semillas": [int(x.stem.split("_")[-1]) for x in seed_files],
               "n_observaciones_mlp": len(mean_predictions), "n_observaciones_comunes": len(common),
               "n_rutas_comunes": int(common["ruta_id"].nunique()),
               "n_predicciones_glm_original": int(len(glm)), "rutas_mlp_que_superan_glm_en_mae": wins,
               "proporcion_rutas_mlp_mejor_mae": float(wins / max(len(by_route), 1)),
               "verificacion_claves_unicas": True, "verificacion_reales_identicos": True,
               "ensamble": "promedio de cada cuantil por observación entre 30 semillas; no es mezcla exacta de distribuciones"}
    (OUT_DIR / "resumen_auditoria_y_diferencias.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Ensamble regenerado: {len(common):,} observaciones, {common.ruta_id.nunique()} rutas, {len(seed_files)} semillas.")


if __name__ == "__main__":
    main()
