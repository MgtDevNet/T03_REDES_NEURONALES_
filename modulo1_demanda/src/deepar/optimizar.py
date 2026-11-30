"""Búsqueda de hiperparámetros de DeepAR mediante Optuna/TPE.

Uso desde la raíz del repositorio:
    python -m modulo1_demanda.src.deepar.optimizar \\
        --config modulo1_demanda/configs/deepar_optimizacion.yaml

La función objetivo minimiza el promedio simple del Pinball Loss de los
cuantiles configurados, calculado sobre validación autoregresiva. La NLL con
teacher forcing se conserva para entrenar y aplicar parada temprana.
La partición test nunca se utiliza en esta búsqueda.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

try:
    import optuna
except ImportError as exc:  # pragma: no cover - depende del entorno
    raise ImportError(
        "Falta Optuna. Instálelo con: python -m pip install 'optuna>=3.6' "
        "o vuelva a instalar requirements_deepar.txt."
    ) from exc

from .dataset import preparar_particiones_deepar
from .train import (
    MODULE_DIR,
    _construir_modelo,
    _entrenar_semilla,
    _evaluar_pronostico_autoregresivo,
    resolver_config_path,
    seed_all,
)

PARAMETER_NAMES = {
    "hidden_size",
    "num_layers",
    "embedding_dim",
    "dropout",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "window_size",
    "gradient_clip",
}


def _resolver_ruta_proyecto(value: str | Path, base_dir: Path) -> Path:
    """Resuelve una ruta absoluta o relativa a la raíz de módulo1_demanda."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def _cargar_configuraciones(config_path: str | Path) -> tuple[dict, dict, Path]:
    optimization_file = resolver_config_path(config_path)
    optimization_cfg = yaml.safe_load(optimization_file.read_text(encoding="utf-8"))
    if not isinstance(optimization_cfg, dict):
        raise ValueError("La configuración de optimización debe ser un objeto YAML.")
    if "base_config" not in optimization_cfg or "optimization" not in optimization_cfg:
        raise ValueError("Se requieren las claves base_config y optimization.")

    base_file = resolver_config_path(optimization_cfg["base_config"])
    base_cfg = yaml.safe_load(base_file.read_text(encoding="utf-8"))
    if not isinstance(base_cfg, dict):
        raise ValueError("La configuración base de DeepAR debe ser un objeto YAML.")

    opt_cfg = optimization_cfg["optimization"]
    if not isinstance(opt_cfg, dict):
        raise ValueError("optimization debe ser una sección YAML.")
    return base_cfg, opt_cfg, optimization_file


def _validar_rangos(ranges: dict[str, dict]) -> None:
    if not isinstance(ranges, dict) or not ranges:
        raise ValueError("optimization.parameter_ranges debe contener rangos.")
    unknown = set(ranges) - PARAMETER_NAMES
    if unknown:
        raise ValueError(f"Hiperparámetros no reconocidos: {sorted(unknown)}")

    for name, spec in ranges.items():
        if not isinstance(spec, dict) or "type" not in spec or "low" not in spec or "high" not in spec:
            raise ValueError(
                f"El rango de {name} debe definir type, low y high."
            )
        kind = str(spec["type"]).lower()
        low, high = spec["low"], spec["high"]
        if kind == "int":
            if isinstance(low, bool) or isinstance(high, bool):
                raise ValueError(f"Los límites enteros de {name} no son válidos.")
            if int(low) != low or int(high) != high or int(low) > int(high):
                raise ValueError(f"El rango entero de {name} no es válido.")
        elif kind == "float":
            low, high = float(low), float(high)
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError(f"El rango continuo de {name} no es válido.")
            if bool(spec.get("log", False)) and low <= 0:
                raise ValueError(f"El rango logarítmico de {name} debe ser positivo.")
        else:
            raise ValueError(f"El tipo del rango de {name} debe ser int o float.")


def _sugerir_hiperparametros(trial: optuna.Trial, ranges: dict) -> dict[str, int | float]:
    """Sugiere cualquier entero/real dentro de los límites configurados."""
    params: dict[str, int | float] = {}
    for name, spec in ranges.items():
        if str(spec["type"]).lower() == "int":
            params[name] = trial.suggest_int(
                name, int(spec["low"]), int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        else:
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]),
                step=(float(spec["step"]) if spec.get("step") is not None else None),
                log=bool(spec.get("log", False)),
            )
    return params


def _objetivo_pinball(metricas: dict[str, float], quantiles: list[float]) -> float:
    """Promedia con el mismo peso el Pinball Loss de cada cuantil configurado."""
    keys = [
        f"Pinball_P{int(round(q * 100)):02d}_autoregresivo_validacion"
        for q in quantiles
    ]
    missing = [key for key in keys if key not in metricas]
    if missing:
        raise KeyError(f"No se encontraron métricas Pinball para: {missing}")
    values = np.asarray([metricas[key] for key in keys], dtype=float)
    if not np.isfinite(values).all():
        raise FloatingPointError("El Pinball Loss de validación contiene valores no finitos.")
    return float(values.mean())


def _crear_loaders(datasets: dict, cfg: dict) -> dict[str, DataLoader]:
    """Construye solo loaders train y val; test no forma parte del optimizador."""
    common = {
        "num_workers": int(cfg.get("num_workers", 0)),
        "pin_memory": bool(cfg.get("pin_memory", False)),
    }
    return {
        "train": DataLoader(
            datasets["train"], batch_size=int(cfg["batch_size"]),
            shuffle=True, **common,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=int(cfg.get("validation_batch_size", cfg["batch_size"])),
            shuffle=False, **common,
        ),
    }


def _crear_objetivo(base_cfg: dict, opt_cfg: dict, ranges: dict):
    quantiles = [float(q) for q in base_cfg["quantiles"]]
    seed = int(opt_cfg.get("seed", base_cfg.get("seed", 42)))
    validation_samples = int(opt_cfg.get(
        "validation_num_samples", base_cfg.get("validation_num_samples", 100)
    ))
    if validation_samples <= 0:
        raise ValueError("validation_num_samples debe ser positivo.")

    device_name = str(base_cfg.get("device", "auto")).lower()
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_name in {"cpu", "cuda"}:
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Se solicitó CUDA pero PyTorch no detecta una GPU compatible.")
        device = torch.device(device_name)
    else:
        raise ValueError("device debe ser auto, cpu o cuda.")
    torch.set_num_threads(int(base_cfg.get("threads", 2)))

    def objective(trial: optuna.Trial) -> float:
        params = _sugerir_hiperparametros(trial, ranges)
        trial_cfg = copy.deepcopy(base_cfg)
        trial_cfg.update(params)
        trial_cfg["seed"] = seed
        trial_cfg["final_seeds"] = 1
        trial_cfg["validation_num_samples"] = validation_samples
        trial_cfg["validation_batch_size"] = int(opt_cfg.get(
            "validation_batch_size", base_cfg.get("forecast_batch_size", base_cfg["batch_size"])
        ))

        # Los datasets se reconstruyen porque window_size cambia la longitud de
        # las historias. La misma partición temporal se conserva en cada ensayo.
        parts, route_map, preprocessor, datasets, calendar_names = (
            preparar_particiones_deepar(trial_cfg)
        )
        if not len(datasets["train"]) or not len(datasets["val"]):
            raise RuntimeError("Una partición train/val quedó sin ventanas.")
        loaders = _crear_loaders(datasets, trial_cfg)
        history_features = list(trial_cfg["history_features"])
        target_index = history_features.index(str(trial_cfg.get("target", "pasajeros_origen")))
        initial_target_mean = float(np.mean(parts["train"][2]))
        if not np.isfinite(initial_target_mean) or initial_target_mean <= 0:
            initial_target_mean = 1.0

        seed_all(seed)
        model = _construir_modelo(
            cfg=trial_cfg,
            route_count=len(route_map),
            calendar_count=len(calendar_names),
            target_index=target_index,
            initial_target_mean=initial_target_mean,
            unknown_route_idx=route_map.get("__UNK__"),
        ).to(device)
        model, history, best_epoch, best_val_nll = _entrenar_semilla(
            model, loaders, trial_cfg, device, seed
        )

        validation_metrics = _evaluar_pronostico_autoregresivo(
            model=model,
            loader=loaders["val"],
            cfg=trial_cfg,
            preprocessor=preprocessor,
            quantiles=quantiles,
            device=device,
            seed=seed + int(trial_cfg.get("validation_seed_offset", 100000)),
        )
        score = _objetivo_pinball(validation_metrics, quantiles)

        trial.set_user_attr("best_epoch", int(best_epoch))
        trial.set_user_attr("validation_nll_teacher_forcing", float(best_val_nll))
        trial.set_user_attr("validation_mae_autoregressive", float(
            validation_metrics["MAE_autoregresivo_validacion"]
        ))
        trial.set_user_attr("validation_rmse_autoregressive", float(
            validation_metrics["RMSE_autoregresivo_validacion"]
        ))
        trial.set_user_attr("validation_num_samples", validation_samples)
        for q in quantiles:
            key = f"Pinball_P{int(round(q * 100)):02d}_autoregresivo_validacion"
            trial.set_user_attr(key, float(validation_metrics[key]))
        trial.set_user_attr("history_epochs", len(history))

        del model, loaders, datasets, parts
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return score

    return objective


def _guardar_resultados(
    study: optuna.Study,
    base_cfg: dict,
    opt_cfg: dict,
    ranges: dict,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state"),
    )
    trials.to_csv(output_dir / "historial_optuna.csv", index=False, encoding="utf-8")

    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not completed:
        raise RuntimeError("Optuna no tiene ensayos completados para seleccionar.")
    ordered = sorted(completed, key=lambda item: float(item.value))
    top_rows = []
    for rank, trial in enumerate(ordered[:10], start=1):
        top_rows.append({
            "puesto": rank,
            "trial": int(trial.number),
            "pinball_promedio_validacion": float(trial.value),
            "MAE_validacion": trial.user_attrs.get("validation_mae_autoregressive"),
            "RMSE_validacion": trial.user_attrs.get("validation_rmse_autoregressive"),
            "NLL_validacion_teacher_forcing": trial.user_attrs.get("validation_nll_teacher_forcing"),
            **trial.params,
        })
    pd.DataFrame(top_rows).to_csv(
        output_dir / "mejores_ensayos.csv", index=False, encoding="utf-8"
    )

    best = ordered[0]
    optimized_cfg = copy.deepcopy(base_cfg)
    optimized_cfg.update(best.params)
    # Identidades de salida independientes: el entrenamiento optimizado no
    # sobrescribe los artefactos del DeepAR original.
    optimized_cfg["output"] = {
        "model_dir": "models/deepar_optimizado",
        "results_dir": "results/deepar_optimizado",
        "figures_dir": "figures/deepar_optimizado",
    }
    optimized_config_path = _resolver_ruta_proyecto(
        opt_cfg.get("optimized_config_path", "configs/deepar_optimizado.yaml"),
        MODULE_DIR,
    )
    optimized_config_path.parent.mkdir(parents=True, exist_ok=True)
    optimized_config_path.write_text(
        yaml.safe_dump(optimized_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    best_record = {
        "study_name": study.study_name,
        "objective": "mean_pinball_loss_autoregressive_validation",
        "objective_value": float(best.value),
        "best_trial": int(best.number),
        "best_params": best.params,
        "best_user_attrs": best.user_attrs,
        "parameter_ranges": ranges,
        "n_trials_total": len(study.trials),
        "n_trials_complete": len(completed),
        "optimized_config_path": str(optimized_config_path),
    }
    (output_dir / "mejores_hiperparametros.json").write_text(
        json.dumps(best_record, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (output_dir / "mejores_hiperparametros.yaml").write_text(
        yaml.safe_dump(best_record, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return optimized_config_path


def run(config_path: str | Path, n_trials_override: int | None = None) -> None:
    base_cfg, opt_cfg, _ = _cargar_configuraciones(config_path)
    ranges = opt_cfg.get("parameter_ranges", {})
    _validar_rangos(ranges)

    n_trials = int(n_trials_override if n_trials_override is not None else opt_cfg.get("n_trials", 40))
    if n_trials <= 0:
        raise ValueError("n_trials debe ser un entero positivo.")
    sampler_seed = int(opt_cfg.get("sampler_seed", 2026))
    startup_trials = int(opt_cfg.get("n_startup_trials", 12))
    if startup_trials < 1:
        raise ValueError("n_startup_trials debe ser positivo.")

    output_dir = _resolver_ruta_proyecto(
        opt_cfg.get("output_dir", "results/deepar/optimizacion"), MODULE_DIR
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    database_name = str(opt_cfg.get("database_filename", "optuna_deepar.db"))
    database_path = (output_dir / database_name).resolve()
    storage_url = f"sqlite:///{database_path.as_posix()}"
    study_name = str(opt_cfg.get("study_name", "deepar_pinball_tpe"))

    sampler = optuna.samplers.TPESampler(
        seed=sampler_seed,
        n_startup_trials=startup_trials,
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )
    print(f"Dispositivo: {base_cfg.get('device', 'auto')}")
    print(f"Ensayos adicionales: {n_trials}")
    print(f"Estudio persistente: {database_path}")
    print("Objetivo: promedio de Pinball Loss en validación autoregresiva")
    print("La partición test no se utiliza durante la optimización.")

    objective = _crear_objetivo(base_cfg, opt_cfg, ranges)
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        gc_after_trial=True,
        show_progress_bar=bool(opt_cfg.get("show_progress_bar", True)),
    )
    config_path_out = _guardar_resultados(study, base_cfg, opt_cfg, ranges, output_dir)
    print("\nOptimización finalizada.")
    print(f"Mejor Pinball Loss: {study.best_value:.6f}")
    print(f"Mejores hiperparámetros: {output_dir / 'mejores_hiperparametros.yaml'}")
    print(f"Historial: {output_dir / 'historial_optuna.csv'}")
    print(f"Configuración para entrenamiento final: {config_path_out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Optimiza los hiperparámetros de DeepAR con Optuna/TPE."
    )
    parser.add_argument(
        "--config",
        default="modulo1_demanda/configs/deepar_optimizacion.yaml",
        help="YAML que indica la configuración base y los rangos de búsqueda.",
    )
    parser.add_argument(
        "--n-trials", type=int, default=None,
        help="Número de ensayos adicionales (sobrescribe el YAML).",
    )
    args = parser.parse_args(argv)
    run(args.config, n_trials_override=args.n_trials)


if __name__ == "__main__":
    main()
