"""Entrenamiento reproducible del modelo GRU global con covariables futuras y cuantiles.

Modo demo (< 2 min):
    python -m modulo1_demanda.src.gru.train --config modulo1_demanda/configs/gru_demo.yaml

Experimento final (30 semillas):
    python -m modulo1_demanda.src.gru.train --config modulo1_demanda/configs/gru.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from ..evaluation import metricas_por_grupo, metricas_pronostico
from .dataset import (
    ajustar_preprocesador_gru,
    cargar_datos_gru,
    invertir_objetivo_gru,
    transformar_particion_gru,
)
from .model import GRUGlobalCuantiles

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
    error = y[:, None, :] - pred
    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)[None, :, None]
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def _resolver_ruta(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    for base in (Path.cwd(), ROOT, MODULE_DIR):
        cand = (base / p).resolve()
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")


def _a_tensores(part: tuple, route_map: dict[str, int], hist_cols, static_cols, prep: dict) -> TensorDataset:
    _, _, _, y, meta = part
    xh, xf, xs, yt = transformar_particion_gru(part, prep, hist_cols, static_cols)
    route_idx = np.asarray([route_map[str(r)] for r in meta["ruta_id"]], dtype=np.int64)
    sample_idx = np.arange(len(y), dtype=np.int64)
    return TensorDataset(
        torch.from_numpy(xh),
        torch.from_numpy(xf),
        torch.from_numpy(xs),
        torch.from_numpy(yt),
        torch.from_numpy(route_idx),
        torch.from_numpy(sample_idx),
    )


def _evaluar_loss(model: GRUGlobalCuantiles, loader: DataLoader, device: str, quantiles: list[float]) -> float:
    model.eval()
    total, n_total = 0.0, 0
    with torch.no_grad():
        for xh, xf, xs, y, r_idx, _ in loader:
            xh, xf, xs, y, r_idx = [t.to(device) for t in (xh, xf, xs, y, r_idx)]
            loss = pinball_loss(model(xh, xf, xs, r_idx), y, quantiles)
            n = len(y)
            total += float(loss.item()) * n
            n_total += n
    return total / max(n_total, 1)


def _generar_pronosticos(
    model: GRUGlobalCuantiles,
    loader: DataLoader,
    part: tuple,
    device: str,
    quantiles: list[float],
    prep: dict,
    seed: int,
) -> pd.DataFrame:
    model.eval()
    rows = []
    meta_df = part[4]
    y_real_all = part[3]
    with torch.no_grad():
        for xh, xf, xs, _, r_idx, s_idx in loader:
            xh, xf, xs, r_idx = [t.to(device) for t in (xh, xf, xs, r_idx)]
            pred_std = model(xh, xf, xs, r_idx).cpu().numpy()
            pred_pax = invertir_objetivo_gru(pred_std, prep)
            for j, orig_i in enumerate(s_idx.numpy().tolist()):
                m = meta_df.iloc[orig_i]
                real_vec = np.asarray(y_real_all[orig_i], dtype=float)
                for h in range(real_vec.shape[0]):
                    fecha_obj = pd.Timestamp(m["fecha_inicio"]) + pd.Timedelta(days=h)
                    row = {
                        "ruta_id": str(m["ruta_id"]),
                        "bloque_id": str(m.get("bloque_id", "")),
                        "ventana_test": str(m.get("ventana_test", "")),
                        "fecha_origen": pd.Timestamp(m["fecha_origen"]).date().isoformat(),
                        "fecha": fecha_obj.date().isoformat(),
                        "horizonte": int(h + 1),
                        "semilla": int(seed),
                        "real": float(real_vec[h]),
                    }
                    for qi, q in enumerate(quantiles):
                        row[f"p{int(round(q * 100)):02d}"] = float(pred_pax[j, qi, h])
                    rows.append(row)
    return pd.DataFrame(rows)


def _guardar_curvas(historial: pd.DataFrame, out_path: Path) -> None:
    if historial.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for _, grp in historial.groupby("semilla"):
        ax.plot(grp["epoca"], grp["loss_train"], alpha=0.18, lw=0.8)
        ax.plot(grp["epoca"], grp["loss_val"], alpha=0.18, lw=0.8, ls="--")
    med = historial.groupby("epoca")[["loss_train", "loss_val"]].median()
    ax.plot(med.index, med["loss_train"], lw=2.3, label="Entrenamiento (mediana)")
    ax.plot(med.index, med["loss_val"], lw=2.3, label="Validación (mediana)")
    ax.set_title("Curvas de aprendizaje — GRU Global (Pinball loss en log1p estandarizado)")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pinball loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run(config_path: str | Path) -> dict:
    """Entrena `final_seeds` corridas del modelo GRU global y guarda checkpoints, métricas y ensamble."""
    t0_total = time.perf_counter()
    cfg_file = _resolver_ruta(config_path)
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

    req_dev = str(cfg.get("device", "auto")).lower()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if req_dev == "auto" else req_dev
    torch.set_num_threads(int(cfg.get("threads", 4)))

    hist_cols = list(cfg["history_features"])
    fut_cols = list(cfg["future_features"])
    static_cols = list(cfg.get("static_features", []))
    quantiles = [float(q) for q in cfg["quantiles"]]

    parts = cargar_datos_gru(cfg)
    prep = ajustar_preprocesador_gru(parts["train"], hist_cols, static_cols)

    rutas_train = sorted(parts["train"][4]["ruta_id"].astype(str).unique().tolist())
    route_map = {r: i for i, r in enumerate(rutas_train)}

    # Filtrar val/test a rutas con embedding aprendido en train
    for split in ("val", "test"):
        meta_s = parts[split][4]
        ok = meta_s["ruta_id"].astype(str).isin(route_map).to_numpy()
        parts[split] = (
            parts[split][0][ok],
            parts[split][1][ok],
            parts[split][2][ok],
            parts[split][3][ok],
            meta_s.loc[ok].reset_index(drop=True),
        )

    ds_train = _a_tensores(parts["train"], route_map, hist_cols, static_cols, prep)
    ds_val = _a_tensores(parts["val"], route_map, hist_cols, static_cols, prep)
    ds_test = _a_tensores(parts["test"], route_map, hist_cols, static_cols, prep)

    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg.get("num_workers", 0))
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model_dir = MODULE_DIR / cfg["output"]["model_dir"]
    results_dir = MODULE_DIR / cfg["output"]["results_dir"]
    figures_dir = MODULE_DIR / cfg["output"]["figures_dir"]
    seeds_pred_dir = results_dir / "pronosticos_semillas"
    for d in (model_dir, results_dir, figures_dir, seeds_pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    (model_dir / "preprocesador.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")

    base_seed = int(cfg["seed"])
    n_seeds = int(cfg.get("final_seeds", 1))
    seeds = [base_seed + i for i in range(n_seeds)]

    hist_rows = []
    seed_metrics_rows = []
    best_global_val = float("inf")
    best_seed = seeds[0]
    n_params = 0
    q_cols = [f"p{int(round(q * 100)):02d}" for q in quantiles]
    ens_accum = None
    ens_base = None

    for seed in seeds:
        t0_s = time.perf_counter()
        seed_all(seed)
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=g
        )

        model = GRUGlobalCuantiles(
            n_history=len(hist_cols),
            n_future=len(fut_cols),
            n_static=len(static_cols),
            n_routes=len(route_map),
            horizon=int(cfg["horizon"]),
            quantiles=quantiles,
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            route_embed_dim=int(cfg.get("route_embed_dim", 16)),
            dropout=float(cfg["dropout"]),
        ).to(device)
        n_params = model.contar_parametros()

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        best_val = float("inf")
        best_state = None
        wait = 0
        best_epoch = 0

        for ep in range(1, int(cfg["epochs"]) + 1):
            model.train()
            tr_sum, tr_n = 0.0, 0
            for xh, xf, xs, y, r_idx, _ in train_loader:
                xh, xf, xs, y, r_idx = [t.to(device) for t in (xh, xf, xs, y, r_idx)]
                opt.zero_grad()
                loss = pinball_loss(model(xh, xf, xs, r_idx), y, quantiles)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("gradient_clip", 1.0)))
                opt.step()
                tr_sum += float(loss.item()) * len(y)
                tr_n += len(y)

            tr_loss = tr_sum / max(tr_n, 1)
            val_loss = _evaluar_loss(model, val_loader, device, quantiles)
            hist_rows.append({"semilla": seed, "epoca": ep, "loss_train": tr_loss, "loss_val": val_loss})

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= int(cfg["patience"]):
                    break

        model.load_state_dict(best_state)
        ckpt = {
            "seed": seed,
            "state_dict": best_state,
            "route_map": route_map,
            "config": cfg,
            "n_params": n_params,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
        }
        torch.save(ckpt, model_dir / f"gru_semilla_{seed}.pt")
        if best_val < best_global_val:
            best_global_val = best_val
            best_seed = seed
            torch.save(ckpt, model_dir / "gru_global.pt")

        pred_df = _generar_pronosticos(model, test_loader, parts["test"], device, quantiles, prep, seed)
        pred_df = pred_df.sort_values(["ventana_test", "ruta_id", "fecha"]).reset_index(drop=True)
        pred_df.to_csv(seeds_pred_dir / f"semilla_{seed}.csv", index=False, encoding="utf-8")

        met = metricas_pronostico(pred_df, quantiles)
        elapsed_s = time.perf_counter() - t0_s
        seed_metrics_rows.append({
            "semilla": seed,
            "mejor_epoca": best_epoch,
            "best_val_loss": best_val,
            "tiempo_seg": round(elapsed_s, 2),
            **met,
        })

        if ens_accum is None:
            ens_accum = pred_df[q_cols].to_numpy(dtype=np.float64)
            ens_base = pred_df[["ventana_test", "fecha_origen", "fecha", "horizonte", "ruta_id", "real"]].copy()
        else:
            ens_accum += pred_df[q_cols].to_numpy(dtype=np.float64)

        print(f"[Semilla {seed}] ep={best_epoch} | val_loss={best_val:.4f} | MAE={met['MAE']:.2f} | IC90={met['Cobertura_IC90_pct']:.1f}% | {elapsed_s:.1f}s")

    hist_df = pd.DataFrame(hist_rows)
    hist_df.to_csv(results_dir / "historial_entrenamiento.csv", index=False, encoding="utf-8")
    _guardar_curvas(hist_df, figures_dir / "curvas_entrenamiento_gru.png")

    seeds_df = pd.DataFrame(seed_metrics_rows)
    seeds_df.to_csv(results_dir / "metricas_semillas.csv", index=False, encoding="utf-8")

    # Ensamble de cuantiles promedio entre semillas
    ens_df = ens_base.copy()
    ens_vals = ens_accum / len(seeds)
    for j, col in enumerate(q_cols):
        ens_df[col] = np.round(ens_vals[:, j], 2)
    ens_df["modelo"] = "GRU_Global_Ensamble"
    ens_df.to_csv(results_dir / "pronosticos_30d_gru_ensamble.csv", index=False, encoding="utf-8")

    ens_met = metricas_pronostico(ens_df, quantiles)
    pd.DataFrame([{"modelo": "GRU_Global_Ensamble", "n_semillas": len(seeds), **ens_met}]).to_csv(
        results_dir / "metricas_ensamble.csv", index=False, encoding="utf-8"
    )
    metricas_por_grupo(ens_df, ["ventana_test"], quantiles).to_csv(
        results_dir / "metricas_por_ventana.csv", index=False, encoding="utf-8"
    )

    elapsed_total = time.perf_counter() - t0_total
    meta_out = {
        "modelo": "GRUGlobalCuantiles",
        "device": device,
        "n_rutas_train": len(route_map),
        "n_parametros_entrenables": n_params,
        "n_semillas": len(seeds),
        "mejor_semilla_val": best_seed,
        "best_val_loss": best_global_val,
        "tiempo_total_seg": round(elapsed_total, 2),
        "metricas_ensamble": ens_met,
    }
    (model_dir / "metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento del modelo GRU global (Módulo 1).")
    parser.add_argument("--config", required=True, help="Ruta al archivo YAML (ej. modulo1_demanda/configs/gru_demo.yaml)")
    args = parser.parse_args()
    res = run(args.config)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
