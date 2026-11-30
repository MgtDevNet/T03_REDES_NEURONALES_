"""Búsqueda sistemática de hiperparámetros para GRUGlobalCuantiles usando exclusivamente validación.

Ejecución desde la raíz del repositorio:
    python -m modulo1_demanda.src.gru.search --search-config modulo1_demanda/configs/gru_search.yaml
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from ..evaluation import metricas_pronostico
from .dataset import (
    ajustar_preprocesador_gru,
    cargar_datos_gru,
    invertir_objetivo_gru,
)
from .model import GRUGlobalCuantiles
from .train import _a_tensores, _evaluar_loss, _resolver_ruta, pinball_loss, seed_all

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "modulo1_demanda"


def _evaluar_val_pasajeros(model, loader, val_part, device, quantiles, prep) -> dict[str, float]:
    model.eval()
    preds_list, reals_list = [], []
    y_real_all = val_part[3]
    with torch.no_grad():
        for xh, xf, xs, _, r_idx, s_idx in loader:
            xh, xf, xs, r_idx = [t.to(device) for t in (xh, xf, xs, r_idx)]
            pred_pax = invertir_objetivo_gru(model(xh, xf, xs, r_idx).cpu().numpy(), prep)
            for j, orig_i in enumerate(s_idx.numpy().tolist()):
                reals_list.append(np.asarray(y_real_all[orig_i], dtype=float))
                preds_list.append(pred_pax[j])  # [Q, H]

    y_flat = np.concatenate(reals_list, axis=0)
    preds_arr = np.concatenate(preds_list, axis=1)  # [Q, N*H]
    df_eval = pd.DataFrame({"real": y_flat})
    for qi, q in enumerate(quantiles):
        df_eval[f"p{int(round(q * 100)):02d}"] = preds_arr[qi]
    return metricas_pronostico(df_eval, quantiles)


def run_search(search_config_path: str | Path) -> pd.DataFrame:
    search_file = _resolver_ruta(search_config_path)
    scfg = yaml.safe_load(search_file.read_text(encoding="utf-8"))
    base_cfg_file = _resolver_ruta(scfg["base_config"])
    base_cfg = yaml.safe_load(base_cfg_file.read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(base_cfg.get("threads", 4)))

    hist_cols = list(base_cfg["history_features"])
    fut_cols = list(base_cfg["future_features"])
    static_cols = list(base_cfg.get("static_features", []))
    quantiles = [float(q) for q in base_cfg["quantiles"]]

    parts = cargar_datos_gru(base_cfg)
    prep = ajustar_preprocesador_gru(parts["train"], hist_cols, static_cols)
    rutas_train = sorted(parts["train"][4]["ruta_id"].astype(str).unique().tolist())
    route_map = {r: i for i, r in enumerate(rutas_train)}

    meta_val = parts["val"][4]
    ok_val = meta_val["ruta_id"].astype(str).isin(route_map).to_numpy()
    val_part = (
        parts["val"][0][ok_val],
        parts["val"][1][ok_val],
        parts["val"][2][ok_val],
        parts["val"][3][ok_val],
        meta_val.loc[ok_val].reset_index(drop=True),
    )

    ds_train = _a_tensores(parts["train"], route_map, hist_cols, static_cols, prep)
    ds_val = _a_tensores(val_part, route_map, hist_cols, static_cols, prep)

    batch_size = int(scfg.get("batch_size_search", base_cfg["batch_size"]))
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False)

    seed = int(scfg.get("search_seed", 42))
    max_epochs = int(scfg.get("max_epochs_search", 30))
    patience = int(scfg.get("patience_search", 6))

    results = []
    best_idx = 0
    best_val_loss = float("inf")

    for i, cand in enumerate(scfg["candidates"]):
        t0 = time.perf_counter()
        seed_all(seed)
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=g)

        model = GRUGlobalCuantiles(
            n_history=len(hist_cols),
            n_future=len(fut_cols),
            n_static=len(static_cols),
            n_routes=len(route_map),
            horizon=int(base_cfg["horizon"]),
            quantiles=quantiles,
            hidden_size=int(cand["hidden_size"]),
            num_layers=int(cand["num_layers"]),
            route_embed_dim=int(cand.get("route_embed_dim", 16)),
            dropout=float(cand["dropout"]),
        ).to(device)

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cand["learning_rate"]),
            weight_decay=float(base_cfg["weight_decay"]),
        )
        best_v, best_ep, wait = float("inf"), 0, 0
        best_state = None

        for ep in range(1, max_epochs + 1):
            model.train()
            for xh, xf, xs, y, r_idx, _ in train_loader:
                xh, xf, xs, y, r_idx = [t.to(device) for t in (xh, xf, xs, y, r_idx)]
                opt.zero_grad()
                loss = pinball_loss(model(xh, xf, xs, r_idx), y, quantiles)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(base_cfg.get("gradient_clip", 1.0)))
                opt.step()

            v_loss = _evaluar_loss(model, val_loader, device, quantiles)
            if v_loss < best_v:
                best_v, best_ep, wait = v_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_state)
        val_met = _evaluar_val_pasajeros(model, val_loader, val_part, device, quantiles, prep)
        elapsed = time.perf_counter() - t0

        row = {
            "config_name": cand["name"],
            "hidden_size": int(cand["hidden_size"]),
            "num_layers": int(cand["num_layers"]),
            "dropout": float(cand["dropout"]),
            "learning_rate": float(cand["learning_rate"]),
            "route_embed_dim": int(cand.get("route_embed_dim", 16)),
            "n_params": model.contar_parametros(),
            "best_epoch": best_ep,
            "val_pinball_std": round(best_v, 5),
            "val_MAE": round(val_met["MAE"], 2),
            "val_RMSE": round(val_met["RMSE"], 2),
            "val_IC90_pct": round(val_met["Cobertura_IC90_pct"], 2),
            "tiempo_seg": round(elapsed, 2),
            "device": device,
        }
        results.append(row)
        print(f"[{i+1}/{len(scfg['candidates'])}] {cand['name']} | val_loss={best_v:.5f} | val_MAE={val_met['MAE']:.2f} | params={row['n_params']:,} | {elapsed:.1f}s")
        if best_v < best_val_loss:
            best_val_loss = best_v
            best_idx = i

    res_df = pd.DataFrame(results).sort_values("val_pinball_std").reset_index(drop=True)
    out_csv = (ROOT / scfg["output_csv"]).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False, encoding="utf-8")

    # Guardar grafico de busqueda de hiperparametros
    fig_dir = MODULE_DIR / base_cfg["output"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(res_df["config_name"][::-1], res_df["val_MAE"][::-1], color="#38bdf8")
    ax.set_xlabel("MAE en Validación (pasajeros)")
    ax.set_title("Búsqueda de hiperparámetros — GRU Global (evaluación estricta en validación)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "busqueda_hiperparametros_gru.png", dpi=150)
    plt.close(fig)

    # Exportar mejor YAML listo para 30 semillas
    best_cand = scfg["candidates"][best_idx]
    best_cfg = copy.deepcopy(base_cfg)
    for k in ("hidden_size", "num_layers", "dropout", "learning_rate", "route_embed_dim"):
        if k in best_cand:
            best_cfg[k] = best_cand[k]
    out_yaml = (ROOT / scfg["output_best_yaml"]).resolve()
    out_yaml.write_text(yaml.safe_dump(best_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"\nMejor configuración: {best_cand['name']} -> guardada en {out_yaml}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Búsqueda de hiperparámetros para GRU Global.")
    parser.add_argument("--search-config", default="modulo1_demanda/configs/gru_search.yaml")
    args = parser.parse_args()
    run_search(args.search_config)


if __name__ == "__main__":
    main()
