"""Pruebas unitarias para GRUGlobalCuantiles, flota.py y predict.py."""
from __future__ import annotations

import unittest

import pandas as pd
import torch

from modulo1_demanda.src import flota
from modulo1_demanda.src.gru.model import GRUGlobalCuantiles
from modulo1_demanda.src.predict import predecir


class TestGRUYOperacion(unittest.TestCase):
    def test_gru_forma_cuantiles_monotonos_y_gradientes(self) -> None:
        quantiles = [0.05, 0.10, 0.50, 0.75, 0.90, 0.95]
        model = GRUGlobalCuantiles(
            n_history=5,
            n_future=12,
            n_static=1,
            n_routes=20,
            horizon=30,
            quantiles=quantiles,
            hidden_size=32,
            num_layers=1,
            route_embed_dim=8,
            dropout=0.10,
        )
        xh = torch.randn(4, 56, 5)
        xf = torch.randn(4, 30, 12)
        xs = torch.randn(4, 1)
        r_idx = torch.tensor([0, 3, 7, 12], dtype=torch.long)

        out = model(xh, xf, xs, r_idx)
        self.assertEqual(tuple(out.shape), (4, 6, 30))
        self.assertTrue(bool((out[:, 1:, :] >= out[:, :-1, :]).all()))
        loss = out.mean()
        loss.backward()
        grads_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        self.assertTrue(grads_ok)
        self.assertGreater(model.contar_parametros(), 0)

    def test_flota_lee_yaml_sin_piso_05_y_coordina_corredor(self) -> None:
        p_bus = flota.cargar_params_default("BUS")
        p_buseta = flota.cargar_params_default("BUSETA")
        self.assertEqual(p_bus["capacidad_sillas"], 40)
        self.assertEqual(p_buseta["capacidad_sillas"], 28)

        # Ciclo de 40h con 16h de operación -> 0.4 vueltas/día (sin piso artificial 0.5)
        df_largo = flota.dimensionar(pd.Series([120.0]), {"tiempo_ciclo_horas": 40.0})
        self.assertAlmostEqual(float(df_largo["vueltas_dia"].iloc[0]), 0.4, places=3)
        self.assertGreater(float(df_largo["costo_total_cop"].iloc[0]), 0.0)

        # Corredor bidireccional: despachos_ciclo = max(desp_ida, desp_regreso)
        df_corr = flota.dimensionar_corredor(
            pd.Series([100.0, 40.0]), pd.Series([60.0, 200.0]), {"tiempo_ciclo_horas": 8.0}
        )
        self.assertEqual(list(df_corr["despachos_ciclo"]), [4, 7])

    def test_predict_ventana_valida_y_rechaza_fecha_fuera_de_rango(self) -> None:
        df_ok = predecir("50001_11001", "2025-10-01", horizonte=30)
        self.assertEqual(len(df_ok), 30)
        self.assertTrue({"fecha", "p50", "p75", "p90", "p95"}.issubset(df_ok.columns))
        self.assertEqual(df_ok["fecha"].iloc[0], "2025-10-01")
        self.assertTrue(str(df_ok["modelo"].iloc[0]).startswith("GRU_Global"))
        self.assertTrue((df_ok["p05"] <= df_ok["p50"]).all())
        self.assertTrue((df_ok["p50"] <= df_ok["p90"]).all())
        self.assertTrue((df_ok["p90"] <= df_ok["p95"]).all())

        with self.assertRaises(ValueError):
            predecir("11001_76001", "2026-04-01", horizonte=30)


if __name__ == "__main__":
    unittest.main()
