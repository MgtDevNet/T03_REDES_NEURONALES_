"""Regenera las figuras de resultados del MLP global con rezagos.

Ejecutar desde la raíz del repositorio:
    python -m modulo1_demanda.src.mlp.generar_figuras_resultados

Usa CSV ya calculados; no entrena redes ni consulta servicios externos.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "modulo1_demanda"
RES = MOD / "results" / "mlp"
ENS_DIR = RES / "ensamble"
FIG = MOD / "figures" / "mlp"
KEYS = ["ruta_id", "fecha", "ventana_test", "horizonte"]
QCOLS = ["p05", "p10", "p50", "p75", "p90", "p95"]


def figure_variability(metrics: pd.DataFrame, metric: str, destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.boxplot(metrics[metric].dropna().to_numpy(), vert=True, showmeans=True)
    ax.set_ylabel(metric)
    ax.set_title(f"Variabilidad de {metric} entre 30 semillas")
    ax.set_xticks([1], ["MLP global con rezagos"])
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def figure_learning(history: pd.DataFrame, destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    max_epoch = int(history["epoca"].max())
    grid = np.arange(1, max_epoch + 1)
    train_curves, val_curves = [], []
    for _, g in history.groupby("semilla"):
        g = g.set_index("epoca").reindex(grid)
        train = g["loss_train"].interpolate(limit_area="inside").to_numpy(float)
        val = g["loss_validacion"].interpolate(limit_area="inside").to_numpy(float)
        train_curves.append(train)
        val_curves.append(val)
        ax.plot(grid, train, alpha=0.12, linewidth=0.7)
        ax.plot(grid, val, alpha=0.12, linewidth=0.7, linestyle="--")
    train_arr, val_arr = np.vstack(train_curves), np.vstack(val_curves)
    with np.errstate(all="ignore"):
        ax.plot(grid, np.nanmedian(train_arr, axis=0), linewidth=2.2, label="Mediana train")
        ax.plot(grid, np.nanmedian(val_arr, axis=0), linewidth=2.2, label="Mediana validación")
    best_idx = history.groupby("semilla")["loss_validacion"].idxmin()
    best_epochs = history.loc[best_idx, "epoca"].to_numpy(dtype=float)
    median_best = float(np.median(best_epochs))
    ax.axvline(median_best, linestyle=":", linewidth=1.8,
               label=f"Mediana mejor época = {median_best:.1f}")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida pinball estandarizada")
    ax.set_title("Curvas de aprendizaje de las 30 semillas")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def figure_horizon(seed_files: list[Path], predictions: pd.DataFrame, destination: Path) -> None:
    pred = predictions.copy()
    pred["abs_ens"] = np.abs(pred["real"] - pred["ens_p50"])
    pred["abs_glm"] = np.abs(pred["real"] - pred["glm_p50"])
    ens = pred.groupby("horizonte")["abs_ens"].mean()
    glm = pred.groupby("horizonte")["abs_glm"].mean()
    seed_horizon = []
    for path in seed_files:
        d = pd.read_csv(path, usecols=["horizonte", "real", "p50"])
        d["abs_error"] = np.abs(d["real"] - d["p50"])
        by = d.groupby("horizonte")["abs_error"].mean()
        seed_horizon.append(by.rename(path.stem))
    mean_individual = pd.concat(seed_horizon, axis=1).mean(axis=1)
    x = ens.index.to_numpy(int)
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    ax.plot(x, mean_individual.reindex(x), marker="o", markersize=3, label="MLP: media de 30 semillas")
    ax.plot(x, ens.reindex(x), marker="o", markersize=3, label="MLP: ensamble")
    ax.plot(x, glm.reindex(x), marker="o", markersize=3, label="GLM")
    ax.set_xlim(1, 30)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Día del horizonte")
    ax.set_ylabel("MAE (pasajeros)")
    ax.set_title("Error absoluto medio según el día del horizonte")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def figure_forecast(predictions: pd.DataFrame, destination: Path, window_name: str) -> None:
    subset = predictions[predictions["ventana_test"].eq(window_name)]
    if subset.empty:
        raise ValueError(f"No se encontraron predicciones de {window_name}.")
    route = subset.groupby("ruta_id")["real"].mean().idxmax()
    d = subset[subset["ruta_id"].eq(route)].copy()
    d["fecha"] = pd.to_datetime(d["fecha"])
    d = d.sort_values("fecha")
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    ax.plot(d["fecha"], d["real"], marker="o", label="Demanda observada")
    ax.plot(d["fecha"], d["ens_p50"], marker="o", label="MLP ensamble P50")
    ax.fill_between(d["fecha"], d["ens_p50"], d["ens_p90"], alpha=0.2, label="Banda P50–P90")
    ax.set_title(f"{window_name}: ruta {route}")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Pasajeros")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def figure_architecture(destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    boxes = [
        (0.2, 1.45, 2.0, 1.55, "Historia 56 × 4\n224 variables"),
        (2.6, 1.45, 1.6, 1.55, "Distancia +\nembedding ruta\n1 + 16"),
        (4.6, 1.45, 1.25, 1.55, "Dense\n512\nReLU"),
        (6.25, 1.45, 1.25, 1.55, "Dense\n256\nReLU"),
        (7.9, 1.45, 1.25, 1.55, "Dense\n128\nReLU"),
        (9.55, 1.45, 2.2, 1.55, "Salida cuantílica\n30 días × 6\n180 valores"),
    ]
    centers = []
    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fill=False, linewidth=1.4)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)
        centers.append((x + w, y + h / 2))
    for (x1, y1), (x2, y2) in zip(centers[:-1], [(b[0], b[1] + b[3] / 2) for b in boxes[1:]]):
        ax.add_patch(FancyArrowPatch((x1 + 0.03, y1), (x2 - 0.03, y2), arrowstyle="->", mutation_scale=12))
    ax.text(6.0, 0.68, "Dropout = 0,20 entre capas ocultas  |  324.852 parámetros entrenables", ha="center", fontsize=10)
    ax.text(10.65, 0.95, "P05 < P10 < P50 < P75 < P90 < P95\nIncrementos positivos con softplus", ha="center", fontsize=8.5)
    ax.set_title("MLP global con rezagos: arquitectura y dimensiones", pad=12)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(RES / "metricas_semillas.csv")
    history = pd.read_csv(RES / "historial_entrenamiento.csv")
    predictions = pd.read_csv(ENS_DIR / "pronosticos_ensamble_mlp_30_semillas.csv")
    seed_files = sorted((RES / "pronosticos_semillas").glob("semilla_*.csv"),
                        key=lambda p: int(p.stem.split("_")[-1]))
    if len(seed_files) != 30:
        raise ValueError(f"Se requieren 30 archivos de pronósticos; encontrados: {len(seed_files)}")
    figure_variability(metrics, "MAE", FIG / "variabilidad_mae_30_semillas.png")
    figure_variability(metrics, "RMSE", FIG / "variabilidad_rmse_30_semillas.png")
    figure_learning(history, FIG / "curvas_entrenamiento_30_semillas_con_parada.png")
    figure_horizon(seed_files, predictions, FIG / "mae_por_dia_horizonte_glm_mlp.png")
    figure_forecast(predictions, FIG / "pronostico_ejemplo_p50_p90_w1_receso.png", "W1_Oct2025_Receso")
    figure_forecast(predictions, FIG / "pronostico_ejemplo_p50_p90_w3.png", "W3_Mar2026_Reciente")
    figure_architecture(FIG / "arquitectura_detallada.png")
    print(f"Figuras regeneradas en {FIG}")


if __name__ == "__main__":
    main()
