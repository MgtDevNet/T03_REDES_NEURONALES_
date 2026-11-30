"""Entrenamiento y evaluación final de DeepAR global para el Módulo 1.

Demo:
    python -m modulo1_demanda.src.deepar.train --config modulo1_demanda/configs/deepar_demo.yaml

Experimento final (30 semillas):
    python -m modulo1_demanda.src.deepar.train --config modulo1_demanda/configs/deepar.yaml
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from ..evaluation import metricas_por_grupo, metricas_pronostico
from .dataset import preparar_particiones_deepar
from .model import DeepAR, negative_binomial_nll

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "modulo1_demanda"
KEYS = ["ruta_id", "fecha", "ventana_test", "horizonte"]
QUANTILE_COLUMNS = ["p05", "p10", "p50", "p75", "p90", "p95"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolver_config_path(config_path: str | Path) -> Path:
    requested = Path(config_path).expanduser()
    candidates = [requested] if requested.is_absolute() else [
        Path.cwd() / requested,
        ROOT / requested,
        MODULE_DIR / requested,
    ]
    checked: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in checked:
            checked.append(resolved)
            if resolved.is_file():
                return resolved
    raise FileNotFoundError(
        f"No se encontró la configuración {config_path!s}. Rutas revisadas: "
        + "; ".join(map(str, checked))
    )


def _validar_configuracion(cfg: dict) -> None:
    required = [
        "seed", "window_size", "horizon", "history_features", "static_features",
        "calendar_features", "hidden_size", "num_layers", "embedding_dim", "dropout",
        "batch_size", "forecast_batch_size", "epochs", "patience", "learning_rate",
        "weight_decay", "gradient_clip", "num_samples", "quantiles", "final_seeds",
        "optimizer", "loss",
        "output", "temporal_split",
    ]
    if not isinstance(cfg, dict):
        raise ValueError("El YAML debe contener un objeto de configuración.")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Faltan claves obligatorias en la configuración: {missing}")
    for name in (
        "window_size", "horizon", "hidden_size", "num_layers", "embedding_dim",
        "batch_size", "forecast_batch_size", "epochs", "patience", "num_samples", "final_seeds",
    ):
        if int(cfg[name]) <= 0:
            raise ValueError(f"'{name}' debe ser positivo.")
    for name in ("learning_rate", "gradient_clip"):
        if float(cfg[name]) <= 0:
            raise ValueError(f"'{name}' debe ser positivo.")
    if float(cfg["weight_decay"]) < 0:
        raise ValueError("weight_decay no puede ser negativo.")
    if str(cfg["optimizer"]).lower() != "adamw":
        raise ValueError("Esta implementación utiliza optimizer: adamw.")
    if str(cfg["loss"]).lower() != "negative_binomial_nll":
        raise ValueError("Esta implementación utiliza loss: negative_binomial_nll.")
    if not 0 <= float(cfg["dropout"]) < 1:
        raise ValueError("dropout debe estar en [0, 1).")
    if not cfg["history_features"] or not cfg["calendar_features"]:
        raise ValueError("history_features y calendar_features no pueden estar vacías.")
    quantiles = [float(q) for q in cfg["quantiles"]]
    if (
        quantiles != sorted(quantiles)
        or len(quantiles) != len(set(quantiles))
        or any(q <= 0 or q >= 1 for q in quantiles)
        or not any(np.isclose(q, 0.50) for q in quantiles)
    ):
        raise ValueError("quantiles deben estar ordenados, ser únicos e incluir 0.50.")
    if not isinstance(cfg["output"], dict):
        raise ValueError("output debe ser una sección YAML.")
    for name in ("model_dir", "results_dir", "figures_dir"):
        if name not in cfg["output"]:
            raise ValueError(f"Falta output.{name}.")
    if not isinstance(cfg["temporal_split"], dict):
        raise ValueError("temporal_split debe ser una sección YAML.")


def _resolve_output_dir(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (MODULE_DIR / path).resolve()


def _construir_modelo(cfg: dict, route_count: int, calendar_count: int,
                       target_index: int, initial_target_mean: float,
                       unknown_route_idx: int | None = None) -> DeepAR:
    return DeepAR(
        n_history=len(cfg["history_features"]),
        n_static=len(cfg["static_features"]),
        n_routes=route_count,
        n_past_time=calendar_count,
        n_future_time=calendar_count,
        horizon=int(cfg["horizon"]),
        target_index=target_index,
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        embedding_dim=int(cfg["embedding_dim"]),
        dropout=float(cfg["dropout"]),
        initial_target_mean=max(float(initial_target_mean), 1e-3),
        initial_dispersion=float(cfg.get("initial_dispersion", 10.0)),
        unknown_route_idx=unknown_route_idx,
    )


def _crear_loaders(datasets: dict, cfg: dict) -> dict[str, DataLoader]:
    loaders = {}
    for name, dataset in datasets.items():
        batch_size = (
            int(cfg["forecast_batch_size"]) if name == "test" else int(cfg["batch_size"])
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=int(cfg.get("num_workers", 0)),
            pin_memory=bool(cfg.get("pin_memory", False)),
        )
    return loaders


def _mover_lote(batch, device):
    return tuple(value.to(device, non_blocking=True) for value in batch)


def _evaluar_nll(model: DeepAR, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n_total = 0
    with torch.no_grad():
        for batch in loader:
            (x_hist, x_static, y_raw, y_scaled, route_idx,
             past_time, future_time, _) = _mover_lote(batch, device)
            mu, theta = model(
                x_hist, x_static, route_idx, past_time, future_time, y_scaled
            )
            loss = negative_binomial_nll(mu, theta, y_raw)
            total += float(loss.item()) * len(y_raw)
            n_total += len(y_raw)
    if n_total == 0:
        raise RuntimeError("La partición de validación no contiene ventanas.")
    return total / n_total


def _evaluar_pronostico_autoregresivo(
    model: DeepAR,
    loader: DataLoader,
    cfg: dict,
    preprocessor: dict,
    quantiles: list[float],
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Evalúa la validación mediante trayectorias autoregresivas, sin teacher forcing.

    Cada trayectoria usa sus propios conteos simulados como entrada del siguiente
    paso. La semilla se fija antes del muestreo para que la evaluación sea
    reproducible entre ejecuciones con la misma configuración.
    """
    model.eval()
    seed_all(int(seed))
    q_tensor = torch.tensor(quantiles, dtype=torch.float32, device=device)
    target_mean = float(preprocessor["target_log1p_mean"])
    target_scale = float(preprocessor["target_log1p_scale"])
    n_samples = int(cfg.get("validation_num_samples", 100))
    if n_samples <= 0:
        raise ValueError("validation_num_samples debe ser positivo.")

    frames: list[pd.DataFrame] = []
    with torch.no_grad():
        for batch in loader:
            (x_hist, x_static, y_raw, _, route_idx,
             past_time, future_time, _) = _mover_lote(batch, device)
            paths = model.sample_paths(
                x_hist=x_hist,
                x_static=x_static,
                route_idx=route_idx,
                past_time=past_time,
                future_time=future_time,
                num_samples=n_samples,
                target_log_mean=target_mean,
                target_log_scale=target_scale,
            )
            # paths: [lote, muestras, horizonte]. Se resumen las trayectorias
            # en los mismos cuantiles usados en la evaluación final.
            predictions = torch.quantile(paths, q_tensor, dim=1).permute(1, 0, 2)
            predictions = predictions.clamp_min(0.0).cpu().numpy()
            actual = y_raw.cpu().numpy()

            rows: list[dict] = []
            for row_idx in range(actual.shape[0]):
                for step in range(actual.shape[1]):
                    row = {"real": float(actual[row_idx, step])}
                    for q_idx, q in enumerate(quantiles):
                        row[f"p{int(round(q * 100)):02d}"] = float(
                            predictions[row_idx, q_idx, step]
                        )
                    rows.append(row)
            frames.append(pd.DataFrame(rows))

    if not frames:
        raise RuntimeError("La validación autoregresiva no contiene observaciones.")
    result = metricas_pronostico(pd.concat(frames, ignore_index=True), quantiles)
    return {
        f"{key}_autoregresivo_validacion": float(value)
        for key, value in result.items()
    }


def _entrenar_semilla(
    model: DeepAR,
    loaders: dict[str, DataLoader],
    cfg: dict,
    device: torch.device,
    seed: int,
) -> tuple[DeepAR, list[dict], int, float]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    without_improvement = 0
    history: list[dict] = []

    for epoch in range(int(cfg["epochs"])):
        model.train()
        loss_sum = 0.0
        n_total = 0
        for batch in loaders["train"]:
            (x_hist, x_static, y_raw, y_scaled, route_idx,
             past_time, future_time, _) = _mover_lote(batch, device)
            optimizer.zero_grad(set_to_none=True)
            mu, theta = model(
                x_hist, x_static, route_idx, past_time, future_time, y_scaled
            )
            loss = negative_binomial_nll(mu, theta, y_raw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg["gradient_clip"])
            )
            optimizer.step()
            loss_sum += float(loss.item()) * len(y_raw)
            n_total += len(y_raw)

        if n_total == 0:
            raise RuntimeError("La partición de entrenamiento no contiene ventanas.")
        train_loss = loss_sum / n_total
        val_loss = _evaluar_nll(model, loaders["val"], device)
        history.append({
            "semilla": int(seed), "epoca": int(epoch + 1),
            "nll_train": float(train_loss), "nll_validacion": float(val_loss),
        })

        if val_loss < best_loss - float(cfg.get("min_delta", 1e-5)):
            best_loss = val_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            without_improvement = 0
        else:
            without_improvement += 1
            if without_improvement >= int(cfg["patience"]):
                break

    if best_state is None:
        raise RuntimeError(f"La semilla {seed} terminó sin un estado válido.")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, best_loss


def _pronosticar_semilla(
    model: DeepAR,
    loader: DataLoader,
    test_part: tuple,
    cfg: dict,
    quantiles: list[float],
    preprocessor: dict,
    device: torch.device,
    seed: int,
) -> pd.DataFrame:
    model.eval()
    rows: list[dict] = []
    q_tensor = torch.tensor(quantiles, dtype=torch.float32, device=device)
    target_mean = float(preprocessor["target_log1p_mean"])
    target_scale = float(preprocessor["target_log1p_scale"])

    with torch.no_grad():
        for batch in loader:
            (x_hist, x_static, y_raw, _, route_idx,
             past_time, future_time, sample_idx) = _mover_lote(batch, device)
            paths = model.sample_paths(
                x_hist=x_hist,
                x_static=x_static,
                route_idx=route_idx,
                past_time=past_time,
                future_time=future_time,
                num_samples=int(cfg["num_samples"]),
                target_log_mean=target_mean,
                target_log_scale=target_scale,
            )
            # torch.quantile produce [Q, lote, horizonte]; se lleva a [lote, Q, horizonte].
            prediction = torch.quantile(paths, q_tensor, dim=1).permute(1, 0, 2)
            prediction = prediction.clamp_min(0.0).cpu().numpy()
            y_original = y_raw.cpu().numpy()
            indices = sample_idx.cpu().numpy().tolist()

            for batch_row, original_idx in enumerate(indices):
                meta_row = test_part[3].iloc[int(original_idx)]
                for step in range(y_original.shape[1]):
                    date_value = pd.Timestamp(meta_row["fecha_inicio"]) + pd.Timedelta(days=step)
                    row = {
                        "ruta_id": str(meta_row["ruta_id"]),
                        "bloque_id": meta_row.get("bloque_id", ""),
                        "ventana_test": str(meta_row.get("ventana_test", "")),
                        "fecha_origen": pd.Timestamp(meta_row["fecha_origen"]).date().isoformat(),
                        "fecha": date_value.date().isoformat(),
                        "real": float(y_original[batch_row, step]),
                        "semilla": int(seed),
                        "horizonte": int(step + 1),
                    }
                    for quantile_idx, quantile in enumerate(quantiles):
                        row[f"p{int(round(quantile * 100)):02d}"] = float(
                            prediction[batch_row, quantile_idx, step]
                        )
                    rows.append(row)

    if not rows:
        raise RuntimeError("No se generaron pronósticos para la partición de prueba.")
    predictions = pd.DataFrame(rows)
    return predictions.sort_values(KEYS).reset_index(drop=True)


def _calcular_denominadores_mase() -> tuple[float, dict[str, float]]:
    """Usa exactamente el denominador estacional lag_7 del cierre del MLP/GLM."""
    from ..modelos_referencia import (
        asignar_particion_y_horizonte,
        preparar_features_sin_fuga,
    )

    features = asignar_particion_y_horizonte(preparar_features_sin_fuga())
    train = features.loc[
        (features["split"] == "train")
        & (features["dia_sin_registro_origen"] == 0)
    ].copy()
    train["ruta_id"] = train["ruta_id"].astype(str)
    train["error_naive_lag7"] = (
        train["pasajeros_origen"].astype(float) - train["lag_7"].astype(float)
    ).abs()
    train = train.loc[np.isfinite(train["error_naive_lag7"])]
    if train.empty:
        raise RuntimeError("No fue posible calcular denominadores MASE sobre train.")
    global_denominator = float(train["error_naive_lag7"].mean())
    if not np.isfinite(global_denominator) or global_denominator <= 0:
        raise ValueError("El denominador global MASE no es positivo y finito.")
    route_denominators = train.groupby("ruta_id")["error_naive_lag7"].mean().to_dict()
    return global_denominator, {str(k): float(v) for k, v in route_denominators.items()}


def _metricas_por_semilla(
    predictions: pd.DataFrame,
    quantiles: list[float],
    seed: int,
    best_epoch: int,
    best_val_nll: float,
    mase_denominator: float,
) -> dict:
    metrics = metricas_pronostico(predictions, quantiles)
    metrics.update({
        "semilla": int(seed),
        "mejor_epoca": int(best_epoch),
        "nll_validacion": float(best_val_nll),
        "MASE_global": float(metrics["MAE"] / mase_denominator),
        "denominador_MASE_global": float(mase_denominator),
    })
    return metrics


def _construir_ensamble(
    prediction_dir: Path,
    seeds: list[int],
    output_path: Path,
) -> pd.DataFrame:
    """Promedia los cuantiles de cada semilla, validando claves y reales idénticos."""
    base: pd.DataFrame | None = None
    sums = {column: None for column in QUANTILE_COLUMNS}
    for seed in seeds:
        path = prediction_dir / f"semilla_{seed}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Falta la salida de pronósticos {path}.")
        current = pd.read_csv(
            path,
            dtype={"ruta_id": str, "fecha": str, "ventana_test": str},
        ).sort_values(KEYS).reset_index(drop=True)
        required = set(KEYS + ["real"] + QUANTILE_COLUMNS)
        missing = required - set(current.columns)
        if missing:
            raise ValueError(f"Faltan columnas en {path.name}: {sorted(missing)}")

        if base is None:
            base = current[KEYS + ["bloque_id", "fecha_origen", "real"]].copy()
            for column in QUANTILE_COLUMNS:
                sums[column] = current[column].to_numpy(dtype=np.float64, copy=True)
        else:
            if len(current) != len(base) or not current[KEYS].equals(base[KEYS]):
                raise ValueError(f"Las claves de {path.name} no coinciden con la primera semilla.")
            if not np.allclose(
                current["real"].to_numpy(float), base["real"].to_numpy(float),
                rtol=1e-7, atol=1e-6,
            ):
                raise ValueError(f"Los valores reales no coinciden en {path.name}.")
            for column in QUANTILE_COLUMNS:
                sums[column] += current[column].to_numpy(dtype=np.float64)

    if base is None:
        raise RuntimeError("No hay archivos de pronósticos para consolidar.")
    result = base.copy()
    for column in QUANTILE_COLUMNS:
        result[column] = sums[column] / float(len(seeds))
    result[QUANTILE_COLUMNS] = np.maximum.accumulate(
        result[QUANTILE_COLUMNS].to_numpy(dtype=float), axis=1
    )
    result.to_csv(output_path, index=False, encoding="utf-8")
    return result


def _guardar_resultados_evaluacion(
    ensemble: pd.DataFrame,
    individual_metrics: list[dict],
    quantiles: list[float],
    seeds: list[int],
    prediction_dir: Path,
    results_dir: Path,
    mase_global: float,
    mase_by_route: dict[str, float],
) -> None:
    seed_metrics = pd.DataFrame(individual_metrics).sort_values("semilla")
    seed_metrics.to_csv(results_dir / "metricas_semillas.csv", index=False, encoding="utf-8")

    numeric_metrics = [
        col for col in seed_metrics.select_dtypes(include=[np.number]).columns
        if col not in {"semilla", "n_observaciones", "mejor_epoca", "denominador_MASE_global"}
    ]
    summary_rows = []
    for metric in numeric_metrics:
        values = seed_metrics[metric].dropna().to_numpy(dtype=float)
        summary_rows.append({
            "metrica": metric,
            "media": float(values.mean()) if len(values) else np.nan,
            "desviacion_estandar": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "minimo": float(values.min()) if len(values) else np.nan,
            "maximo": float(values.max()) if len(values) else np.nan,
            "n_semillas": int(len(values)),
        })
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(
        results_dir / "metricas_resumen_semillas.csv", index=False, encoding="utf-8"
    )
    if len(seeds) == 30:
        summary_frame.to_csv(
            results_dir / "metricas_resumen_30_semillas.csv", index=False, encoding="utf-8"
        )

    ensemble_metrics = metricas_pronostico(ensemble, quantiles)
    ensemble_metrics.update({
        "MASE_global": float(ensemble_metrics["MAE"] / mase_global),
        "denominador_MASE_global": float(mase_global),
        "n_semillas": int(len(seeds)),
    })
    pd.DataFrame([ensemble_metrics]).to_csv(
        results_dir / "metricas_globales_ensamble.csv", index=False, encoding="utf-8"
    )

    for group, filename in [
        (["ventana_test"], "metricas_por_ventana_ensamble.csv"),
        (["horizonte"], "metricas_por_horizonte_ensamble.csv"),
        (["ventana_test", "horizonte"], "metricas_por_ventana_y_horizonte_ensamble.csv"),
    ]:
        metric_table = metricas_por_grupo(ensemble, group, quantiles)
        metric_table.to_csv(results_dir / filename, index=False, encoding="utf-8")

    route_metrics = metricas_por_grupo(ensemble, ["ruta_id"], quantiles)
    route_mae = route_metrics.set_index("ruta_id")["MAE"]
    mase_rows = []
    for route_id, mae in route_mae.items():
        denominator = mase_by_route.get(str(route_id), np.nan)
        fallback = not np.isfinite(denominator) or denominator <= 0
        used_denominator = mase_global if fallback else denominator
        route_metrics.loc[route_metrics["ruta_id"] == route_id, "denominador_MASE"] = used_denominator
        route_metrics.loc[route_metrics["ruta_id"] == route_id, "tipo_denominador_MASE"] = (
            "global_fallback" if fallback else "ruta"
        )
        route_metrics.loc[route_metrics["ruta_id"] == route_id, "MASE"] = float(mae / used_denominator)
        mase_rows.append({
            "modelo": "DeepAR_ensamble",
            "ruta_id": str(route_id),
            "MAE": float(mae),
            "denominador_MASE": float(used_denominator),
            "tipo_denominador": "global_fallback" if fallback else "ruta",
            "MASE": float(mae / used_denominator),
        })
    route_metrics.to_csv(
        results_dir / "metricas_por_ruta_ensamble.csv", index=False, encoding="utf-8"
    )

    global_mase_rows = [{
        "modelo": "DeepAR_ensamble", "MAE": float(ensemble_metrics["MAE"]),
        "denominador_MASE_global": mase_global,
        "MASE_global": float(ensemble_metrics["MAE"] / mase_global),
        "n_observaciones": int(ensemble_metrics["n_observaciones"]),
    }]
    route_mase_rows = list(mase_rows)
    for seed in seeds:
        forecast = pd.read_csv(
            prediction_dir / f"semilla_{seed}.csv", dtype={"ruta_id": str}
        )
        seed_mae = float(np.mean(np.abs(forecast["real"] - forecast["p50"])))
        global_mase_rows.append({
            "modelo": "DeepAR_individual", "semilla": int(seed), "MAE": seed_mae,
            "denominador_MASE_global": mase_global,
            "MASE_global": seed_mae / mase_global,
            "n_observaciones": int(len(forecast)),
        })
        by_route = forecast.groupby("ruta_id", sort=True)
        for route_id, group in by_route:
            denominator = mase_by_route.get(str(route_id), np.nan)
            fallback = not np.isfinite(denominator) or denominator <= 0
            used_denominator = mase_global if fallback else denominator
            mae = float(np.mean(np.abs(group["real"].to_numpy(float) - group["p50"].to_numpy(float))))
            route_mase_rows.append({
                "modelo": "DeepAR_individual", "semilla": int(seed),
                "ruta_id": str(route_id), "MAE": mae,
                "denominador_MASE": used_denominator,
                "tipo_denominador": "global_fallback" if fallback else "ruta",
                "MASE": mae / used_denominator,
            })

    pd.DataFrame(global_mase_rows).to_csv(
        results_dir / "mase_global_modelos_semillas.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(route_mase_rows).to_csv(
        results_dir / "mase_por_ruta_modelos_semillas.csv", index=False, encoding="utf-8"
    )


def _guardar_curvas(histories: list[dict], path: Path) -> None:
    if not histories:
        return
    frame = pd.DataFrame(histories)
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, group in frame.groupby("semilla"):
        ax.plot(group["epoca"], group["nll_train"], alpha=0.18, linewidth=0.8)
        ax.plot(group["epoca"], group["nll_validacion"], alpha=0.18,
                linewidth=0.8, linestyle="--")
    medians = frame.groupby("epoca")[["nll_train", "nll_validacion"]].median()
    ax.plot(medians.index, medians["nll_train"], linewidth=2.5, label="Train (mediana)")
    ax.plot(medians.index, medians["nll_validacion"], linewidth=2.5,
            label="Validación (mediana)")
    ax.set_title("DeepAR: pérdida binomial negativa por semilla")
    ax.set_xlabel("Época")
    ax.set_ylabel("Negative log-likelihood")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(config_path: str | Path) -> None:
    config_file = resolver_config_path(config_path)
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    _validar_configuracion(cfg)

    requested_device = str(cfg.get("device", "auto")).lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif requested_device in {"cpu", "cuda"}:
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Se solicitó CUDA pero PyTorch no detecta una GPU compatible.")
        device = torch.device(requested_device)
    else:
        raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'.")
    torch.set_num_threads(int(cfg.get("threads", 2)))

    parts, route_map, preprocessor, datasets, calendar_names = preparar_particiones_deepar(cfg)
    for name, part in parts.items():
        print(f"{name:>5}: {len(part[2]):,} ventanas | {part[3]['ruta_id'].nunique():,} rutas")
    if not all(len(parts[name][2]) for name in ("train", "val", "test")):
        raise RuntimeError("Train, val y test deben contener ventanas.")

    model_dir = _resolve_output_dir(cfg["output"]["model_dir"])
    results_dir = _resolve_output_dir(cfg["output"]["results_dir"])
    figures_dir = _resolve_output_dir(cfg["output"]["figures_dir"])
    prediction_dir = results_dir / "pronosticos_semillas"
    for directory in (model_dir, results_dir, figures_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (results_dir / "config_usada.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    preprocessor_path = model_dir / "preprocesador.json"
    preprocessor_path.write_text(
        json.dumps(preprocessor, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {
        "modelo": "DeepAR global",
        "objetivo": cfg.get("target", "pasajeros_origen"),
        "history_features": list(cfg["history_features"]),
        "static_features": list(cfg["static_features"]),
        "calendar_features": calendar_names,
        "route_map": route_map,
        "window_size": int(cfg["window_size"]),
        "horizon": int(cfg["horizon"]),
        "quantiles": [float(q) for q in cfg["quantiles"]],
        "loss": "negative_binomial_nll",
        "distribution": "NegativeBinomial(mu, theta), Var(Y)=mu+mu^2/theta",
        "forecast_samples_per_seed": int(cfg["num_samples"]),
        "validation_autoregressive_samples": int(cfg.get("validation_num_samples", 100)),
        "validation_autoregressive_seed_offset": int(cfg.get("validation_seed_offset", 100000)),
        "temporal_split": cfg["temporal_split"],
        "calendar_known_in_advance": True,
        "configuracion": str(config_file),
    }
    metadata["target_history_channel_uses_target_log1p_scaler"] = True
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    mase_global, mase_by_route = _calcular_denominadores_mase()
    loaders = _crear_loaders(datasets, cfg)
    quantiles = [float(q) for q in cfg["quantiles"]]
    history_features = list(cfg["history_features"])
    target_index = history_features.index(str(cfg.get("target", "pasajeros_origen")))
    initial_target_mean = float(np.mean(parts["train"][2]))
    if not np.isfinite(initial_target_mean) or initial_target_mean <= 0:
        initial_target_mean = 1.0

    seeds = [int(cfg["seed"]) + offset for offset in range(int(cfg["final_seeds"]))]
    all_histories: list[dict] = []
    individual_metrics: list[dict] = []
    autoregressive_validation_metrics: list[dict] = []

    for seed in seeds:
        print(f"\nEntrenando DeepAR - semilla {seed} ({device})")
        seed_all(seed)
        model = _construir_modelo(
            cfg=cfg,
            route_count=len(route_map),
            calendar_count=len(calendar_names),
            target_index=target_index,
            initial_target_mean=initial_target_mean,
            unknown_route_idx=route_map.get("__UNK__"),
        ).to(device)
        model, seed_history, best_epoch, best_val_nll = _entrenar_semilla(
            model, loaders, cfg, device, seed
        )
        all_histories.extend(seed_history)

        validation_metrics = _evaluar_pronostico_autoregresivo(
            model=model,
            loader=loaders["val"],
            cfg=cfg,
            preprocessor=preprocessor,
            quantiles=quantiles,
            device=device,
            seed=seed + int(cfg.get("validation_seed_offset", 100000)),
        )
        validation_metrics.update({
            "semilla": int(seed),
            "mejor_epoca_seleccionada_por_nll": int(best_epoch),
            "nll_validacion_teacher_forcing": float(best_val_nll),
            "muestras_monte_carlo": int(cfg.get("validation_num_samples", 100)),
        })
        print(
            "  validación autoregresiva: "
            f"MAE={validation_metrics['MAE_autoregresivo_validacion']:.3f}; "
            f"RMSE={validation_metrics['RMSE_autoregresivo_validacion']:.3f}"
        )
        autoregressive_validation_metrics.append(validation_metrics)

        checkpoint = {
            "state_dict": model.state_dict(),
            "seed": seed,
            "route_map": route_map,
            "model_config": {
                "n_history": len(history_features),
                "n_static": len(cfg["static_features"]),
                "n_routes": len(route_map),
                "n_past_time": len(calendar_names),
                "n_future_time": len(calendar_names),
                "horizon": int(cfg["horizon"]),
                "target_index": target_index,
                "hidden_size": int(cfg["hidden_size"]),
                "num_layers": int(cfg["num_layers"]),
                "embedding_dim": int(cfg["embedding_dim"]),
                "dropout": float(cfg["dropout"]),
                "initial_target_mean": initial_target_mean,
                "initial_dispersion": float(cfg.get("initial_dispersion", 10.0)),
                "unknown_route_idx": route_map.get("__UNK__"),
            },
            "best_epoch": best_epoch,
            "best_validation_nll": best_val_nll,
        }
        torch.save(checkpoint, model_dir / f"deepar_semilla_{seed}.pt")

        predictions = _pronosticar_semilla(
            model=model,
            loader=loaders["test"],
            test_part=parts["test"],
            cfg=cfg,
            quantiles=quantiles,
            preprocessor=preprocessor,
            device=device,
            seed=seed,
        )
        predictions.to_csv(
            prediction_dir / f"semilla_{seed}.csv", index=False, encoding="utf-8"
        )
        individual_metrics.append(_metricas_por_semilla(
            predictions, quantiles, seed, best_epoch, best_val_nll, mase_global
        ))
        print(
            f"  mejor época={best_epoch}; NLL validación={best_val_nll:.4f}; "
            f"MAE test={individual_metrics[-1]['MAE']:.3f}; "
            f"MASE={individual_metrics[-1]['MASE_global']:.3f}"
        )

    history_frame = pd.DataFrame(all_histories)
    history_frame.to_csv(
        results_dir / "historial_entrenamiento.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(autoregressive_validation_metrics).sort_values("semilla").to_csv(
        results_dir / "metricas_validacion_autoregresiva_semillas.csv",
        index=False,
        encoding="utf-8",
    )
    _guardar_curvas(all_histories, figures_dir / "curvas_entrenamiento.png")

    ensemble_filename = f"pronosticos_ensamble_deepar_{len(seeds)}_semillas.csv"
    ensemble = _construir_ensamble(
        prediction_dir=prediction_dir,
        seeds=seeds,
        output_path=results_dir / ensemble_filename,
    )
    _guardar_resultados_evaluacion(
        ensemble=ensemble,
        individual_metrics=individual_metrics,
        quantiles=quantiles,
        seeds=seeds,
        prediction_dir=prediction_dir,
        results_dir=results_dir,
        mase_global=mase_global,
        mase_by_route=mase_by_route,
    )
    print("\nDeepAR finalizado.")
    print(f"Pronósticos: {results_dir / ensemble_filename}")
    print(f"Métricas: {results_dir / 'metricas_globales_ensamble.csv'}")
    print(f"Checkpoints: {model_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Entrena DeepAR global para demanda diaria.")
    parser.add_argument(
        "--config", default="modulo1_demanda/configs/deepar.yaml",
        help="Ruta al YAML de configuración.",
    )
    args = parser.parse_args(argv)
    run(args.config)


if __name__ == "__main__":
    main()
