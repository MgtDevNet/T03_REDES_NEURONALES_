"""Dimensionamiento operativo de despachos, flota, conductores y costos (funcion pura).

Consume directamente los parametros de configs/operacion.yaml como fuente unica de verdad
y soporta tanto dimensionamiento por ruta individual como coordinado por par ida/regreso.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "operacion.yaml"


def cargar_config_yaml(config_path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Carga el archivo configs/operacion.yaml completo."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuracion invalida en {path}")
    return data


def cargar_params_default(
    clase_vehiculo: str | None = None,
    config_path: Path | str = CONFIG_PATH,
) -> dict[str, Any]:
    """Construye el diccionario plano de parametros operativos directamente desde operacion.yaml."""
    cfg = cargar_config_yaml(config_path)
    op = cfg["operacion"]
    cond = cfg["conductores"]
    pen = cfg.get("penalizaciones", {})
    vehs = cfg["vehiculos"]

    clase = (clase_vehiculo or op.get("clase_vehiculo_default", "BUS")).upper()
    if clase not in vehs:
        raise ValueError(f"Clase de vehiculo '{clase}' no declarada en {config_path}: {list(vehs)}")
    v_cfg = vehs[clase]

    return {
        "clase_vehiculo": clase,
        "capacidad_sillas": int(v_cfg["capacidad_sillas"]),
        "costo_vehiculo_dia_cop": float(v_cfg["costo_fijo_dia_cop"]),
        "ocupacion_objetivo": float(op["ocupacion_objetivo"]),
        "cuantil_default": str(op.get("cuantil_default", "p90")),
        "dist_linea_recta_km": 120.0,
        "factor_sinuosidad_vial": float(op["factor_sinuosidad_vial"]),
        "velocidad_comercial_kmh": float(op["velocidad_comercial_kmh"]),
        "tiempo_terminal_horas": float(op["tiempo_terminal_horas"]),
        "tiempo_ciclo_horas": None,  # Si es None, se estima desde dist_linea_recta_km
        "horas_operacion_dia": float(op["horas_operacion_dia"]),
        "jornada_max_horas_dia": float(cond["jornada_max_horas_dia"]),
        "dias_trabajo_semana": float(cond["dias_trabajo_semana"]),
        "factor_ausentismo": float(cond["factor_ausentismo"]),
        "costo_conductor_dia_cop": float(cond["costo_conductor_dia_cop"]),
        "costo_pasajero_no_atendido_cop": float(pen.get("costo_pasajero_no_atendido_cop", 45000)),
        "costo_vehiculo_sobrante_dia_cop": float(pen.get("costo_vehiculo_sobrante_dia_cop", v_cfg["costo_fijo_dia_cop"])),
    }


def estimar_tiempo_ciclo_horas(
    dist_linea_recta_km: float,
    factor_sinuosidad_vial: float | None = None,
    velocidad_comercial_kmh: float | None = None,
    tiempo_terminal_horas: float | None = None,
    config_path: Path | str = CONFIG_PATH,
) -> float:
    """Estima el tiempo de ciclo ida y vuelta (horas) usando parametros de operacion.yaml."""
    if factor_sinuosidad_vial is None or velocidad_comercial_kmh is None or tiempo_terminal_horas is None:
        op = cargar_config_yaml(config_path)["operacion"]
        factor_sinuosidad_vial = float(op["factor_sinuosidad_vial"]) if factor_sinuosidad_vial is None else factor_sinuosidad_vial
        velocidad_comercial_kmh = float(op["velocidad_comercial_kmh"]) if velocidad_comercial_kmh is None else velocidad_comercial_kmh
        tiempo_terminal_horas = float(op["tiempo_terminal_horas"]) if tiempo_terminal_horas is None else tiempo_terminal_horas

    dist_vial_km = max(float(dist_linea_recta_km), 10.0) * float(factor_sinuosidad_vial)
    tiempo_sentido = dist_vial_km / max(float(velocidad_comercial_kmh), 15.0)
    return round(2.0 * (tiempo_sentido + float(tiempo_terminal_horas)), 2)


def _resolver_params(params: dict[str, Any] | None, config_path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    params_in = dict(params or {})
    clase = params_in.get("clase_vehiculo")
    base = cargar_params_default(clase_vehiculo=clase, config_path=config_path)
    return {**base, **params_in}


def _calcular_ciclo_y_factores(p: dict[str, Any]) -> tuple[float, float, float, float, float]:
    cap_ef = max(float(p["capacidad_sillas"]) * float(p["ocupacion_objetivo"]), 1.0)
    if p.get("tiempo_ciclo_horas") is not None and float(p["tiempo_ciclo_horas"]) > 0:
        t_ciclo = float(p["tiempo_ciclo_horas"])
    else:
        t_ciclo = estimar_tiempo_ciclo_horas(
            p["dist_linea_recta_km"],
            p["factor_sinuosidad_vial"],
            p["velocidad_comercial_kmh"],
            p["tiempo_terminal_horas"],
        )
    horas_op = max(float(p["horas_operacion_dia"]), 1.0)
    # Sin piso artificial de 0.5: en ciclos > 2 * horas_op, un bus hace < 0.5 vueltas/dia
    vueltas_dia = horas_op / max(t_ciclo, 0.25)
    turnos_bus = horas_op / max(float(p["jornada_max_horas_dia"]), 1.0)
    factor_descanso = 7.0 / max(float(p["dias_trabajo_semana"]), 1.0)
    factor_reserva = factor_descanso * (1.0 + max(float(p["factor_ausentismo"]), 0.0))
    return cap_ef, t_ciclo, vueltas_dia, turnos_bus, factor_reserva


def dimensionar(
    demanda: pd.Series,
    params: dict[str, Any] | None = None,
    config_path: Path | str = CONFIG_PATH,
) -> pd.DataFrame:
    """Calcula despachos, vehiculos, conductores y costos diarios para una ruta individual.

    Nota operativa: asume ciclo de retorno simetrico para reutilizar el vehiculo en la misma ruta.
    Para coordinar ambos sentidos (par ida/regreso), utilizar `dimensionar_corredor()`.
    """
    p = _resolver_params(params, config_path=config_path)
    cap_ef, t_ciclo, vueltas_dia, turnos_bus, factor_reserva = _calcular_ciclo_y_factores(p)

    dem_vals = np.maximum(np.asarray(demanda, dtype=float), 0.0)
    despachos = np.ceil(dem_vals / cap_ef).astype(int)
    vehiculos = np.ceil(despachos / vueltas_dia).astype(int)
    conductores = np.ceil(vehiculos * turnos_bus * factor_reserva).astype(int)

    costo_veh = vehiculos * float(p["costo_vehiculo_dia_cop"])
    costo_cond = conductores * float(p["costo_conductor_dia_cop"])

    return pd.DataFrame(
        {
            "demanda": np.round(dem_vals, 1),
            "despachos": despachos,
            "vehiculos": vehiculos,
            "conductores": conductores,
            "tiempo_ciclo_h": t_ciclo,
            "vueltas_dia": round(vueltas_dia, 3),
            "costo_vehiculos_cop": np.round(costo_veh, 0),
            "costo_conductores_cop": np.round(costo_cond, 0),
            "costo_total_cop": np.round(costo_veh + costo_cond, 0),
        },
        index=demanda.index,
    )


def dimensionar_corredor(
    demanda_ida: pd.Series,
    demanda_regreso: pd.Series | None = None,
    params: dict[str, Any] | None = None,
    config_path: Path | str = CONFIG_PATH,
) -> pd.DataFrame:
    """Dimensiona flota y conductores coordinando el par bidireccional ida/regreso.

    Cuando existe demanda en sentido inverso, cada ciclo completo de un bus cubre un despacho
    de ida y un despacho de regreso; por tanto, los ciclos requeridos del corredor estan
    gobernados por `max(despachos_ida, despachos_regreso)`.
    """
    p = _resolver_params(params, config_path=config_path)
    cap_ef, t_ciclo, vueltas_dia, turnos_bus, factor_reserva = _calcular_ciclo_y_factores(p)

    dem_ida = np.maximum(np.asarray(demanda_ida, dtype=float), 0.0)
    desp_ida = np.ceil(dem_ida / cap_ef).astype(int)

    if demanda_regreso is not None:
        dem_reg = np.maximum(np.asarray(demanda_regreso, dtype=float), 0.0)
        desp_reg = np.ceil(dem_reg / cap_ef).astype(int)
        desp_ciclo = np.maximum(desp_ida, desp_reg)
    else:
        dem_reg = np.zeros_like(dem_ida)
        desp_reg = np.zeros_like(desp_ida)
        desp_ciclo = desp_ida

    vehiculos = np.ceil(desp_ciclo / vueltas_dia).astype(int)
    conductores = np.ceil(vehiculos * turnos_bus * factor_reserva).astype(int)

    costo_veh = vehiculos * float(p["costo_vehiculo_dia_cop"])
    costo_cond = conductores * float(p["costo_conductor_dia_cop"])

    return pd.DataFrame(
        {
            "demanda_ida": np.round(dem_ida, 1),
            "demanda_regreso": np.round(dem_reg, 1),
            "despachos_ida": desp_ida,
            "despachos_regreso": desp_reg,
            "despachos_ciclo": desp_ciclo,
            "vehiculos": vehiculos,
            "conductores": conductores,
            "tiempo_ciclo_h": t_ciclo,
            "vueltas_dia": round(vueltas_dia, 3),
            "costo_vehiculos_cop": np.round(costo_veh, 0),
            "costo_conductores_cop": np.round(costo_cond, 0),
            "costo_total_cop": np.round(costo_veh + costo_cond, 0),
        },
        index=demanda_ida.index,
    )
