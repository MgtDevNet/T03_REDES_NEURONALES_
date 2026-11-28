"""Entrenamiento reproducible del MLP global con cuantiles.

Prueba reducida:
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp_demo.yaml

Experimento final (30 semillas):
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp.yaml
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
from torch.utils.data import DataLoader, TensorDataset

from ..evaluation import metricas_por_grupo, metricas_pronostico
from .dataset import cargar_datos
from .model import MLPRezagos
from .preprocessing import ajustar_preprocesador, invertir_objetivo, transformar_particion

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "modulo1_demanda"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    """Pérdida pinball para predicciones [lote, cuantiles, horizonte]."""
    error = y[:, None, :] - pred
    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)[None, :, None]
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def _dataset_tensores(part, route_map, history_features, static_features, preprocessor):
    x_hist, x_static, y, meta = part
    rutas_desconocidas = sorted(set(meta["ruta_id"].astype(str)) - set(route_map))
    if rutas_desconocidas:
        raise ValueError(f"Hay rutas sin embedding entrenado: {rutas_desconocidas[:10]}")
    xh, xs, yt = transformar_particion(
        part, preprocessor, history_features, static_features
    )
    route_idx = np.asarray([route_map[str(r)] for r in meta["ruta_id"]], dtype=np.int64)
    sample_idx = np.arange(len(y), dtype=np.int64)
    return TensorDataset(
        torch.from_numpy(xh),
        torch.from_numpy(xs),
        torch.from_numpy(yt),
        torch.from_numpy(route_idx),
        torch.from_numpy(sample_idx),
    )


def _resumen_particiones(parts: dict) -> pd.DataFrame:
    filas = []
    for nombre, (_, _, _, meta) in parts.items():
        fila = {"particion": nombre, "ventanas": len(meta), "rutas": meta["ruta_id"].nunique()}
        if nombre == "test" and "ventana_test" in meta:
            fila["ventanas_test"] = meta["ventana_test"].nunique()
        filas.append(fila)
    return pd.DataFrame(filas)


def _evaluar_loader(model, loader, device, quantiles):
    total = 0.0
    n_total = 0
    with torch.no_grad():
        for xh, xs, y, route_idx, _ in loader:
            xh, xs, y, route_idx = [v.to(device) for v in (xh, xs, y, route_idx)]
            loss = pinball_loss(model(xh, xs, route_idx), y, quantiles)
            n = len(y)
            total += float(loss.item()) * n
            n_total += n
    if n_total == 0:
        raise RuntimeError("La partición de evaluación no contiene observaciones.")
    return total / n_total


def _construir_pronosticos(
    model, loader, part, device, quantiles, preprocessor, seed
) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for xh, xs, _, route_idx, sample_idx in loader:
            xh, xs, route_idx = [v.to(device) for v in (xh, xs, route_idx)]
            pred_std = model(xh, xs, route_idx).cpu().numpy()
            pred_original = invertir_objetivo(pred_std, preprocessor)
            for j, original_idx in enumerate(sample_idx.numpy().tolist()):
                meta_row = part[3].iloc[original_idx]
                real = np.asarray(part[2][original_idx], dtype=float)
                for h in range(real.shape[0]):
                    fecha_pred = pd.Timestamp(meta_row["fecha_inicio"]) + pd.Timedelta(days=h)
                    fila = {
                        "ruta_id": str(meta_row["ruta_id"]),
                        "bloque_id": meta_row.get("bloque_id", ""),
                        "ventana_test": meta_row.get("ventana_test", ""),
                        "fecha_origen": pd.Timestamp(meta_row["fecha_origen"]).date().isoformat(),
                        "fecha": fecha_pred.date().isoformat(),
                        "real": float(real[h]),
                        "semilla": int(seed),
                        "horizonte": int(h + 1),
                    }
                    for qi, q in enumerate(quantiles):
                        fila[f"p{int(round(q * 100)):02d}"] = float(pred_original[j, qi, h])
                    rows.append(fila)
    if not rows:
        raise RuntimeError("No se generaron pronósticos para la partición de prueba.")
    return pd.DataFrame(rows)


def _guardar_curvas(historial: pd.DataFrame, path: Path) -> None:
    if historial.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, grupo in historial.groupby("semilla"):
        ax.plot(grupo["epoca"], grupo["loss_train"], alpha=0.18, linewidth=0.8)
        ax.plot(grupo["epoca"], grupo["loss_validacion"], alpha=0.18, linewidth=0.8, linestyle="--")
    resumen = historial.groupby("epoca")[["loss_train", "loss_validacion"]].median()
    ax.plot(resumen.index, resumen["loss_train"], linewidth=2.5, label="Entrenamiento (mediana)")
    ax.plot(resumen.index, resumen["loss_validacion"], linewidth=2.5, label="Validación (mediana)")
    ax.set_title("Curvas de pérdida del MLP por semilla")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pinball loss (objetivo estandarizado)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def resolver_config_path(config_path: str | Path) -> Path:
    """Resuelve el YAML desde el CWD, la raíz del repositorio o el módulo.

    Así el entrenamiento no depende de abrir la terminal en una carpeta
    específica, siempre que se invoque el módulo del proyecto.
    """
    requested = Path(config_path).expanduser()
    if requested.is_absolute():
        candidates = [requested]
    else:
        candidates = [
            Path.cwd() / requested,
            ROOT / requested,
            MODULE_DIR / requested,
        ]

    visited: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)
        if resolved.is_file():
            return resolved

    searched = "\n".join(str(path) for path in visited)
    raise FileNotFoundError(
        f"No se encontró el archivo de configuración {config_path!s}. "
        f"Rutas revisadas:\n{searched}"
    )


def _validar_configuracion(cfg: dict) -> None:
    """Valida los parámetros esenciales antes de crear ventanas o entrenar."""
    if not isinstance(cfg, dict):
        raise ValueError("El archivo YAML debe contener un objeto de configuración.")

    required = [
        "seed", "window_size", "horizon", "history_features", "batch_size",
        "epochs", "patience", "learning_rate", "weight_decay", "hidden_units",
        "dropout", "quantiles", "output", "temporal_split",
    ]
    missing = [name for name in required if name not in cfg]
    if missing:
        raise ValueError(f"Faltan claves obligatorias en la configuración: {missing}")

    for name in ("window_size", "horizon", "batch_size", "epochs", "patience"):
        if int(cfg[name]) <= 0:
            raise ValueError(f"La configuración '{name}' debe ser positiva.")
    if int(cfg.get("window_stride", 7)) <= 0:
        raise ValueError("window_stride debe ser positivo.")
    if float(cfg["learning_rate"]) <= 0 or float(cfg["weight_decay"]) < 0:
        raise ValueError("learning_rate debe ser positivo y weight_decay no negativo.")
    if not 0.0 <= float(cfg["dropout"]) < 1.0:
        raise ValueError("dropout debe estar en el intervalo [0, 1).")
    if not cfg["history_features"]:
        raise ValueError("history_features no puede estar vacío.")
    if not cfg["hidden_units"] or any(int(x) <= 0 for x in cfg["hidden_units"]):
        raise ValueError("hidden_units debe contener dimensiones positivas.")
    if not isinstance(cfg["output"], dict):
        raise ValueError("output debe ser una sección YAML con directorios de salida.")
    for name in ("model_dir", "results_dir", "figures_dir"):
        if name not in cfg["output"]:
            raise ValueError(f"Falta output.{name} en la configuración.")
    if not isinstance(cfg["temporal_split"], dict):
        raise ValueError("temporal_split debe ser una sección YAML.")


def run(config_path: str | Path) -> None:
    config_file = resolver_config_path(config_path)
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    _validar_configuracion(cfg)

    if cfg.get("loss") != "pinball":
        raise ValueError("Esta implementación solo admite loss: pinball.")
    if cfg.get("optimizer") != "adamw":
        raise ValueError("Esta implementación solo admite optimizer: adamw.")
    quantiles = [float(q) for q in cfg["quantiles"]]
    if (
        sorted(quantiles) != quantiles
        or len(set(quantiles)) != len(quantiles)
        or any(q <= 0 or q >= 1 for q in quantiles)
    ):
        raise ValueError("Los cuantiles deben estar ordenados, ser únicos y estar entre 0 y 1.")
    if not any(np.isclose(q, 0.50) for q in quantiles):
        raise ValueError("La lista de cuantiles debe incluir 0.50 para evaluar MAE y RMSE.")

    requested_device = str(cfg.get("device", "auto")).lower()
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested_device in {"cpu", "cuda"}:
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("La configuración solicita CUDA, pero no hay GPU CUDA disponible.")
        device = requested_device
    else:
        raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'.")
    torch.set_num_threads(int(cfg.get("threads", 2)))

    parts = cargar_datos(cfg)
    resumen = _resumen_particiones(parts)
    print("\nVentanas por partición:")
    print(resumen.to_string(index=False))
    vacias = [nombre for nombre, parte in parts.items() if len(parte[2]) == 0]
    if vacias:
        raise RuntimeError(f"Particiones sin ventanas: {vacias}.")

    rutas_train = sorted(parts["train"][3]["ruta_id"].astype(str).unique())
    route_map = {ruta: i for i, ruta in enumerate(rutas_train)}
    for nombre in ("val", "test"):
        rutas_fuera = sorted(set(parts[nombre][3]["ruta_id"].astype(str)) - set(route_map))
        if rutas_fuera:
            raise ValueError(
                f"La partición {nombre} contiene rutas sin ventanas de entrenamiento: {rutas_fuera[:10]}"
            )

    model_dir = MODULE_DIR / cfg["output"]["model_dir"]
    result_dir = MODULE_DIR / cfg["output"]["results_dir"]
    figures_dir = MODULE_DIR / cfg["output"]["figures_dir"]
    predictions_dir = result_dir / "pronosticos_semillas"
    for directory in (model_dir, result_dir, figures_dir, predictions_dir):
        directory.mkdir(parents=True, exist_ok=True)

    history_features = list(cfg["history_features"])
    static_features = list(cfg.get("static_features", []))
    preprocessor = ajustar_preprocesador(parts["train"], history_features, static_features)
    datasets = {
        name: _dataset_tensores(part, route_map, history_features, static_features, preprocessor)
        for name, part in parts.items()
    }

    n_seeds = int(cfg.get("final_seeds", 1))
    if n_seeds < 1:
        raise ValueError("final_seeds debe ser al menos 1.")
    batch_size = int(cfg["batch_size"])
    all_metrics = []
    all_histories = []
    route_count = len(route_map)

    for seed_offset in range(n_seeds):
        seed = int(cfg["seed"]) + seed_offset
        seed_all(seed)
        loaders = {
            name: DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(name == "train"),
                num_workers=int(cfg.get("num_workers", 0)),
            )
            for name, dataset in datasets.items()
        }
        model = MLPRezagos(
            int(cfg["window_size"]),
            len(history_features),
            len(static_features),
            route_count,
            int(cfg["horizon"]),
            quantiles,
            cfg["hidden_units"],
            float(cfg["dropout"]),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )

        best_score = float("inf")
        best_state = None
        best_epoch = 0
        epochs_without_improvement = 0
        seed_history = []

        for epoch in range(int(cfg["epochs"])):
            model.train()
            train_total = 0.0
            train_n = 0
            for xh, xs, y, route_idx, _ in loaders["train"]:
                xh, xs, y, route_idx = [v.to(device) for v in (xh, xs, y, route_idx)]
                optimizer.zero_grad(set_to_none=True)
                loss = pinball_loss(model(xh, xs, route_idx), y, quantiles)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg.get("gradient_clip", 1.0))
                )
                optimizer.step()
                n = len(y)
                train_total += float(loss.item()) * n
                train_n += n

            loss_train = train_total / max(train_n, 1)
            model.eval()
            loss_val = _evaluar_loader(model, loaders["val"], device, quantiles)
            seed_history.append(
                {"semilla": seed, "epoca": epoch + 1,
                 "loss_train": loss_train, "loss_validacion": loss_val}
            )

            if loss_val < best_score:
                best_score = loss_val
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= int(cfg["patience"]):
                    break

        if best_state is None:
            raise RuntimeError(f"La semilla {seed} terminó sin guardar un estado válido.")
        model.load_state_dict(best_state)
        model.eval()
        predictions = _construir_pronosticos(
            model, loaders["test"], parts["test"], device, quantiles, preprocessor, seed
        )
        seed_prediction_file = predictions_dir / f"semilla_{seed}.csv"
        predictions.to_csv(seed_prediction_file, index=False, encoding="utf-8")

        metric_row = {
            "semilla": seed,
            "epocas_entrenadas": len(seed_history),
            "mejor_epoca": best_epoch,
            "pinball_validacion_estandarizado": best_score,
            "n_rutas_test": int(predictions["ruta_id"].nunique()),
            "n_ventanas_test": int(predictions["ventana_test"].nunique()),
        }
        metric_row.update(metricas_pronostico(predictions, quantiles))
        all_metrics.append(metric_row)
        all_histories.extend(seed_history)

        checkpoint = {
            "state_dict": best_state,
            "config": cfg,
            "route_map": route_map,
            "quantiles": quantiles,
            "preprocessor": preprocessor,
            "seed": seed,
            "best_epoch": best_epoch,
        }
        torch.save(checkpoint, model_dir / f"mlp_semilla_{seed}.pt")
        if seed_offset == 0:
            # Alias compatible con el artefacto inicial del experimento.
            torch.save(checkpoint, model_dir / "mlp_global.pt")
            predictions.to_csv(result_dir / "pronosticos.csv", index=False, encoding="utf-8")

        print(
            f"Semilla {seed}: mejor época={best_epoch}; "
            f"pinball validación={best_score:.5f}; "
            f"MAE prueba={metric_row['MAE']:.2f}; RMSE prueba={metric_row['RMSE']:.2f}"
        )

    metrics_df = pd.DataFrame(all_metrics)
    history_df = pd.DataFrame(all_histories)
    metrics_df.to_csv(result_dir / "metricas_semillas.csv", index=False, encoding="utf-8")
    metrics_df.to_csv(result_dir / "semillas.csv", index=False, encoding="utf-8")
    history_df.to_csv(result_dir / "historial_entrenamiento.csv", index=False, encoding="utf-8")
    metrics_df.select_dtypes(include=[np.number]).agg(["mean", "std", "min", "max"]).to_csv(
        result_dir / "metricas_resumen.csv", encoding="utf-8"
    )
    metrics_df.select_dtypes(include=[np.number]).agg(["mean", "std", "min", "max"]).to_csv(
        result_dir / "metricas.csv", encoding="utf-8"
    )

    # Métricas desagregadas para cada semilla, ruta, ventana y tramo del horizonte.
    route_metrics, window_metrics, horizon_metrics, bucket_metrics = [], [], [], []
    for seed in metrics_df["semilla"].tolist():
        pred = pd.read_csv(predictions_dir / f"semilla_{seed}.csv", dtype={"ruta_id": str})
        pred["bloque_horizonte"] = pd.cut(
            pred["horizonte"], bins=[0, 7, 14, 30],
            labels=["dias_1_7", "dias_8_14", "dias_15_30"], include_lowest=True,
        ).astype(str)
        for target_list, groups in [
            (route_metrics, ["ruta_id"]),
            (window_metrics, ["ventana_test"]),
            (horizon_metrics, ["horizonte"]),
            (bucket_metrics, ["bloque_horizonte"]),
        ]:
            grouped = metricas_por_grupo(pred, groups, quantiles)
            grouped.insert(0, "semilla", seed)
            target_list.append(grouped)
    pd.concat(route_metrics, ignore_index=True).to_csv(
        result_dir / "metricas_por_ruta.csv", index=False, encoding="utf-8"
    )
    pd.concat(window_metrics, ignore_index=True).to_csv(
        result_dir / "metricas_por_ventana.csv", index=False, encoding="utf-8"
    )
    pd.concat(horizon_metrics, ignore_index=True).to_csv(
        result_dir / "metricas_por_horizonte.csv", index=False, encoding="utf-8"
    )
    pd.concat(bucket_metrics, ignore_index=True).to_csv(
        result_dir / "metricas_por_bloque_horizonte.csv", index=False, encoding="utf-8"
    )

    (model_dir / "preprocesador.json").write_text(
        json.dumps(preprocessor, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "device": device,
                "routes": rutas_train,
                "route_map": route_map,
                "config": cfg,
                "preprocessor": preprocessor,
                "particiones": resumen.to_dict(orient="records"),
                "semillas": [int(cfg["seed"]) + i for i in range(n_seeds)],
            },
            indent=2,
            default=str,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _guardar_curvas(history_df, figures_dir / "curvas_entrenamiento.png")

    print("\nResumen de semillas:")
    cols = [c for c in ["semilla", "epocas_entrenadas", "MAE", "RMSE", "Cobertura_IC80_pct", "Cobertura_IC90_pct"] if c in metrics_df]
    print(metrics_df[cols].to_string(index=False))
    print(f"\nResultados guardados en: {result_dir}")
    print(f"Modelos guardados en: {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="modulo1_demanda/configs/mlp.yaml",
        help="Ruta al YAML de configuración (relativa al directorio de trabajo actual).",
    )
    args = parser.parse_args()
    run(args.config)
