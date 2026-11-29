"""Diagnostica las combinaciones ruta-origen descartadas en las ventanas de prueba.

Ejecutar desde la raíz del repositorio:
python -m modulo1_demanda.src.mlp.diagnosticar_ventanas_test --config modulo1_demanda/configs/mlp_demo.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..features import validar_serie
from .dataset import MODULE_DIR, ROUTES_PATH, SERIES_PATH, _crear_indicadores_ausencia


def _evaluar_bloque(grupo: pd.DataFrame, origen: pd.Timestamp, cfg: dict) -> tuple[bool, list[str]]:
    """Replica los criterios de construir_ventanas para una ruta y un bloque."""
    window_size = int(cfg["window_size"])
    horizon = int(cfg["horizon"])
    history_features = list(cfg["history_features"])
    target = cfg.get("target", "pasajeros_origen")
    static_features = list(cfg.get("static_features", []))
    grupo = grupo.sort_values("fecha").reset_index(drop=True)
    indices = np.flatnonzero(grupo["fecha"].eq(origen).to_numpy())
    if len(indices) == 0:
        return False, ["ORIGEN_NO_EXISTE_EN_BLOQUE"]

    razones: list[str] = []
    for end in indices:
        start = end - window_size + 1
        stop = end + horizon + 1
        if start < 0:
            razones.append("HISTORIA_INSUFICIENTE")
            continue
        if stop > len(grupo):
            razones.append("HORIZONTE_FUTURO_INSUFICIENTE")
            continue

        fechas = grupo["fecha"].to_numpy(dtype="datetime64[D]")
        fechas_hist = fechas[start : end + 1]
        fechas_fut = fechas[end + 1 : stop]
        if (np.diff(fechas_hist) != np.timedelta64(1, "D")).any():
            razones.append("FECHAS_HISTORICAS_NO_CONSECUTIVAS")
            continue
        if (np.diff(fechas_fut) != np.timedelta64(1, "D")).any() or fechas[end + 1] - fechas[end] != np.timedelta64(1, "D"):
            razones.append("FECHAS_FUTURAS_NO_CONSECUTIVAS")
            continue

        indicador = grupo["dia_sin_registro_origen"].iloc[end + 1 : stop]
        if indicador.isna().any() or indicador.astype(bool).any():
            razones.append("DIA_FUTURO_SIN_REGISTRO_ORIGEN")
            continue

        valores_hist = grupo[history_features].iloc[start : end + 1].to_numpy(dtype=np.float32)
        if not np.isfinite(valores_hist).all():
            razones.append("VARIABLE_HISTORICA_NO_FINITA")
            continue
        valores_objetivo = grupo[target].iloc[end + 1 : stop].to_numpy(dtype=np.float32)
        if not np.isfinite(valores_objetivo).all():
            razones.append("OBJETIVO_FUTURO_NO_FINITO")
            continue

        if static_features:
            estaticas = grupo.iloc[0][static_features].to_numpy(dtype=np.float32)
            if not np.isfinite(estaticas).all():
                razones.append("VARIABLE_ESTATICA_NO_FINITA")
                continue
            cambia = [c for c in static_features if grupo[c].nunique(dropna=False) > 1]
            if cambia:
                razones.append("VARIABLE_ESTATICA_CAMBIA_EN_BLOQUE:" + ",".join(cambia))
                continue

        return True, ["OK"]

    return False, sorted(set(razones)) or ["NO_CUMPLE_CRITERIOS"]


def resolver_config_path(config_path: str | Path) -> Path:
    """Busca configuraciones desde el CWD, la raíz del repo o el módulo."""
    requested = Path(config_path).expanduser()
    root = MODULE_DIR.parent
    candidates = (
        [requested]
        if requested.is_absolute()
        else [Path.cwd() / requested, root / requested, MODULE_DIR / requested]
    )
    visited: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)
        if resolved.is_file():
            return resolved
    searched = "\n".join(str(candidate) for candidate in visited)
    raise FileNotFoundError(
        f"No se encontró la configuración {config_path!s}. Rutas revisadas:\n{searched}"
    )


def diagnosticar(config_path: str | Path) -> pd.DataFrame:
    config_file = resolver_config_path(config_path)
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Falta Polars. Instale las dependencias con: "
            "pip install -r modulo1_demanda/requirements_mlp.txt"
        ) from exc

    rutas = pd.read_csv(ROUTES_PATH, dtype={"ruta_id": str})
    route_ids = cfg.get("route_ids")
    if route_ids:
        route_ids = [str(r) for r in route_ids]
        rutas = rutas[rutas["ruta_id"].isin(route_ids)].copy()

    static_features = list(cfg.get("static_features", []))
    faltan = set(static_features) - set(rutas.columns)
    if faltan:
        raise ValueError(f"Variables estáticas ausentes en rutas.csv: {sorted(faltan)}")

    df = pl.read_parquet(SERIES_PATH).to_pandas()
    df["ruta_id"] = df["ruta_id"].astype(str)
    if route_ids:
        df = df[df["ruta_id"].isin(route_ids)].copy()
    df = df.merge(rutas[["ruta_id"] + static_features], on="ruta_id", how="left", validate="many_to_one")
    df = _crear_indicadores_ausencia(df, list(cfg["history_features"]))
    df = validar_serie(df, target=cfg.get("target", "pasajeros_origen"))

    for nombre in static_features:
        if df[nombre].isna().any():
            mediana = rutas[nombre].median()
            if pd.isna(mediana):
                raise ValueError(f"No hay valores válidos para imputar '{nombre}'.")
            df[nombre] = df[nombre].fillna(float(mediana))

    ventanas = cfg["temporal_split"]["test_windows"]
    filas = []
    rutas_a_revisar = sorted(rutas["ruta_id"].astype(str).unique())
    for ruta in rutas_a_revisar:
        datos_ruta = df[df["ruta_id"].eq(ruta)]
        for ventana in ventanas:
            origen = pd.Timestamp(ventana["origin"]).normalize()
            bloques = [g for _, g in datos_ruta.groupby("bloque_id", sort=False)]
            if not bloques:
                valido, razones = False, ["RUTA_SIN_DATOS"]
            else:
                resultados = [_evaluar_bloque(g, origen, cfg) for g in bloques]
                validos = [r for ok, r in resultados if ok]
                if validos:
                    valido, razones = True, ["OK"]
                else:
                    valido = False
                    razones = sorted({razon for _, lista in resultados for razon in lista if razon != "ORIGEN_NO_EXISTE_EN_BLOQUE"})
                    if not razones:
                        razones = ["ORIGEN_NO_EXISTE_EN_NINGUN_BLOQUE"]
            filas.append({
                "ruta_id": ruta,
                "ventana": ventana["name"],
                "fecha_origen": origen.date().isoformat(),
                "estado": "INCLUIDA" if valido else "DESCARTADA",
                "motivo": "; ".join(razones),
            })

    resultado = pd.DataFrame(filas)
    out_dir = MODULE_DIR / cfg["output"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostico_ventanas_test.csv"
    resultado.to_csv(out_path, index=False)
    print("\nDiagnóstico de combinaciones ruta-origen:\n")
    print(resultado.to_string(index=False))
    print(f"\nCombinaciones esperadas: {len(resultado)}")
    print(f"Incluidas: {(resultado['estado'] == 'INCLUIDA').sum()}")
    print(f"Descartadas: {(resultado['estado'] == 'DESCARTADA').sum()}")
    print(f"Archivo guardado en: {out_path}")
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="modulo1_demanda/configs/mlp_demo.yaml")
    args = parser.parse_args()
    diagnosticar(args.config)
