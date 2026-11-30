"""Funciones compartidas de preparación de series para modelos neuronales."""
from __future__ import annotations

import numpy as np
import pandas as pd


def validar_serie(df: pd.DataFrame, target: str = "pasajeros_origen") -> pd.DataFrame:
    """Valida y ordena la tabla diaria por ruta y bloque temporal."""
    requeridas = {"ruta_id", "fecha", "bloque_id", target}
    faltan = requeridas - set(df.columns)
    if faltan:
        raise ValueError(
            f"Faltan columnas requeridas en series_diarias.parquet: {sorted(faltan)}"
        )

    out = df.copy()
    out["ruta_id"] = out["ruta_id"].astype(str)
    out["fecha"] = pd.to_datetime(out["fecha"], errors="raise").dt.normalize()
    out = out.sort_values(["ruta_id", "bloque_id", "fecha"]).reset_index(drop=True)

    duplicadas = out.duplicated(["ruta_id", "bloque_id", "fecha"], keep=False)
    if duplicadas.any():
        ejemplo = out.loc[duplicadas, ["ruta_id", "bloque_id", "fecha"]].head(3)
        raise ValueError(
            "Hay fechas duplicadas por ruta y bloque. Ejemplos:\n"
            f"{ejemplo.to_string(index=False)}"
        )
    return out


def construir_ventanas(
    df: pd.DataFrame,
    window_size: int,
    horizon: int,
    history_features: list[str],
    target: str = "pasajeros_origen",
    static_features: list[str] | None = None,
    stride: int = 7,
    origin_dates: list[str] | None = None,
):
    """Construye ventanas sin cruzar bloques ni convertir ausencias futuras en demanda cero.

    Los días históricos sin registro se conservan mediante su indicador binario.
    Se descarta la ventana si falta el registro ORIGEN en cualquier día objetivo futuro.
    `origin_dates` fuerza orígenes concretos aunque no coincidan con `stride`.
    """
    if window_size < 1 or horizon < 1:
        raise ValueError("window_size y horizon deben ser enteros positivos.")
    if stride < 1:
        raise ValueError("window_stride debe ser un entero positivo.")

    static_features = static_features or []
    requeridas = set(history_features) | set(static_features) | {target, "dia_sin_registro_origen"}
    faltan = requeridas - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan variables para construir ventanas: {sorted(faltan)}")

    fechas_forzadas = {
        pd.Timestamp(fecha).normalize() for fecha in (origin_dates or [])
    }

    Xh, Xs, Y, meta = [], [], [], []
    for (ruta, bloque), grupo in df.groupby(["ruta_id", "bloque_id"], sort=False):
        grupo = grupo.sort_values("fecha").reset_index(drop=True)
        fechas = grupo["fecha"].to_numpy(dtype="datetime64[D]")
        # En la entrada historica, los dias sin registro (ya marcados con dia_sin_registro_origen=1)
        # pueden traer NaN en pasajeros_origen tras la correccion de build_dataset.py; se reemplazan
        # por 0.0 solo en X_hist manteniendo intacto el objetivo Y para descartar huecos futuros.
        valores_df = grupo[history_features].copy()
        if target in valores_df.columns:
            mask_hist_missing = grupo["dia_sin_registro_origen"].fillna(0).astype(bool)
            valores_df.loc[mask_hist_missing, target] = valores_df.loc[mask_hist_missing, target].fillna(0.0)
        valores = valores_df.to_numpy(dtype=np.float32)
        objetivo = grupo[target].to_numpy(dtype=np.float32)
        estaticas = (
            grupo.iloc[0][static_features].to_numpy(dtype=np.float32)
            if static_features
            else np.empty(0, dtype=np.float32)
        )

        # Las variables estáticas deben mantener un único valor dentro de cada ruta-bloque.
        for nombre in static_features:
            if grupo[nombre].nunique(dropna=False) > 1:
                raise ValueError(
                    f"La variable estática '{nombre}' cambia dentro de la ruta {ruta}, bloque {bloque}."
                )

        for end in range(window_size - 1, len(grupo) - horizon):
            fecha_origen = pd.Timestamp(grupo.loc[end, "fecha"]).normalize()
            if (end - (window_size - 1)) % stride != 0 and fecha_origen not in fechas_forzadas:
                continue

            start = end - window_size + 1
            stop = end + horizon + 1
            fechas_hist = fechas[start : end + 1]
            fechas_fut = fechas[end + 1 : stop]

            if (np.diff(fechas_hist) != np.timedelta64(1, "D")).any():
                continue
            if (np.diff(fechas_fut) != np.timedelta64(1, "D")).any():
                continue
            if fechas[end + 1] - fechas[end] != np.timedelta64(1, "D"):
                continue

            # Los huecos históricos se conservan junto con su indicador binario;
            # los días objetivo futuros sí deben tener registro ORIGEN observado y válido.
            sin_registro_futuro = grupo["dia_sin_registro_origen"].iloc[end + 1 : stop]
            if sin_registro_futuro.isna().any() or sin_registro_futuro.astype(bool).any():
                continue
            if "dia_anomalo_cero_pax" in grupo.columns:
                anomalo_futuro = grupo["dia_anomalo_cero_pax"].iloc[end + 1 : stop]
                if anomalo_futuro.isna().any() or anomalo_futuro.astype(bool).any():
                    continue
            if not np.isfinite(valores[start : end + 1]).all():
                continue
            if not np.isfinite(objetivo[end + 1 : stop]).all():
                continue
            if not np.isfinite(estaticas).all():
                continue

            Xh.append(valores[start : end + 1])
            Xs.append(estaticas)
            Y.append(objetivo[end + 1 : stop])
            meta.append(
                {
                    "ruta_id": str(ruta),
                    "bloque_id": bloque,
                    "fecha_origen": fecha_origen,
                    "fecha_inicio": pd.Timestamp(grupo.loc[end + 1, "fecha"]).normalize(),
                    "fecha_fin": pd.Timestamp(grupo.loc[end + horizon, "fecha"]).normalize(),
                }
            )

    if not Xh:
        raise ValueError(
            "No se construyeron ventanas válidas; revise window_size, horizon, "
            "registros y fechas de origen."
        )

    return (
        np.asarray(Xh, dtype=np.float32),
        np.asarray(Xs, dtype=np.float32),
        np.asarray(Y, dtype=np.float32),
        pd.DataFrame(meta),
    )


def particionar_ventanas(
    meta: pd.DataFrame,
    temporal_split: dict,
    horizon: int,
) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """Asigna particiones usando el intervalo completo que se está pronosticando.

    Una ventana solo pertenece a train o validación cuando los 30 días objetivo
    (o el horizonte configurado) están contenidos en un único periodo de esa partición.
    Las ventanas de prueba se seleccionan por sus orígenes fijos.
    """
    requeridas = {"fecha_origen", "fecha_inicio", "fecha_fin"}
    faltan = requeridas - set(meta.columns)
    if faltan:
        raise ValueError(f"Faltan columnas de metadatos para particionar: {sorted(faltan)}")
    if not temporal_split:
        raise ValueError("La configuración 'temporal_split' es obligatoria.")

    out = meta.copy().reset_index(drop=True)
    for col in ("fecha_origen", "fecha_inicio", "fecha_fin"):
        out[col] = pd.to_datetime(out[col], errors="raise").dt.normalize()

    # Verifica que cada fila describa exactamente un pronóstico directo de `horizon` días.
    inicio_esperado = out["fecha_origen"] + pd.Timedelta(days=1)
    fin_esperado = out["fecha_origen"] + pd.Timedelta(days=horizon)
    incoherentes = (out["fecha_inicio"] != inicio_esperado) | (out["fecha_fin"] != fin_esperado)
    if incoherentes.any():
        raise ValueError("Hay ventanas cuyos días objetivo no corresponden al horizonte configurado.")

    train_mask = pd.Series(False, index=out.index)
    for periodo in temporal_split.get("train_periods", []):
        inicio = pd.Timestamp(periodo["start"]).normalize()
        fin = pd.Timestamp(periodo["end"]).normalize()
        train_mask |= (out["fecha_inicio"] >= inicio) & (out["fecha_fin"] <= fin)

    periodo_val = temporal_split.get("validation")
    if not periodo_val:
        raise ValueError("Falta definir el periodo 'validation' en temporal_split.")
    val_inicio = pd.Timestamp(periodo_val["start"]).normalize()
    val_fin = pd.Timestamp(periodo_val["end"]).normalize()
    val_mask = (out["fecha_inicio"] >= val_inicio) & (out["fecha_fin"] <= val_fin)

    test_mask = pd.Series(False, index=out.index)
    out["ventana_test"] = ""
    ventanas_test = temporal_split.get("test_windows", [])
    if not ventanas_test:
        raise ValueError("Debe definirse al menos una ventana en temporal_split.test_windows.")

    etiquetas_origen = set()
    ventanas_sin_ejemplos = []
    for ventana in ventanas_test:
        nombre = str(ventana["name"])
        origen = pd.Timestamp(ventana["origin"]).normalize()
        inicio = pd.Timestamp(ventana["start"]).normalize()
        fin = pd.Timestamp(ventana["end"]).normalize()
        if origen in etiquetas_origen:
            raise ValueError(f"El origen de prueba {origen.date()} está repetido.")
        etiquetas_origen.add(origen)
        if inicio != origen + pd.Timedelta(days=1) or fin != origen + pd.Timedelta(days=horizon):
            raise ValueError(
                f"La ventana '{nombre}' no coincide con el horizonte de {horizon} días."
            )
        if not (fin < val_inicio or inicio > val_fin):
            raise ValueError(f"La ventana de prueba '{nombre}' se solapa con validación.")

        origen_mask = out["fecha_origen"].eq(origen)
        if not origen_mask.any():
            ventanas_sin_ejemplos.append(nombre)
            continue

        fechas_correctas = out.loc[origen_mask, "fecha_inicio"].eq(inicio) & out.loc[
            origen_mask, "fecha_fin"
        ].eq(fin)
        if not fechas_correctas.all():
            raise ValueError(f"Las fechas objetivo no coinciden con la ventana de prueba '{nombre}'.")
        out.loc[origen_mask, "ventana_test"] = nombre
        test_mask |= origen_mask

    if ventanas_sin_ejemplos:
        raise ValueError(
            "No se construyeron ventanas válidas para estas fechas de prueba: "
            f"{ventanas_sin_ejemplos}. Revise la disponibilidad de registros ORIGEN "
            "en las rutas seleccionadas."
        )

    if (train_mask & val_mask).any() or (train_mask & test_mask).any() or (val_mask & test_mask).any():
        raise ValueError("Se detectó solapamiento entre las particiones temporales.")

    return {
        "train": (train_mask.to_numpy(), out.loc[train_mask].reset_index(drop=True)),
        "val": (val_mask.to_numpy(), out.loc[val_mask].reset_index(drop=True)),
        "test": (test_mask.to_numpy(), out.loc[test_mask].reset_index(drop=True)),
    }
