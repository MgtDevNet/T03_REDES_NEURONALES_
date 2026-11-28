"""Pruebas del preprocesamiento train-only y de las métricas cuantílicas."""
import unittest

import numpy as np
import pandas as pd
import torch

from modulo1_demanda.src.evaluation import metricas_pronostico
from modulo1_demanda.src.mlp.model import MLPRezagos
from modulo1_demanda.src.mlp.preprocessing import (
    ajustar_preprocesador,
    invertir_objetivo,
    transformar_particion,
)


class TestPreprocesamientoMLP(unittest.TestCase):
    def setUp(self):
        self.history_features = [
            "pasajeros_origen",
            "pasajeros_transito",
            "dia_sin_registro_origen",
        ]
        self.static_features = ["dist_linea_recta_km"]

    def crear_particion(self, n, base):
        xh = np.zeros((n, 4, 3), dtype=np.float32)
        xh[:, :, 0] = base + np.arange(n, dtype=np.float32)[:, None]
        xh[:, :, 1] = 2 * base + np.arange(n, dtype=np.float32)[:, None]
        xh[:, :, 2] = 0
        xs = (20 + np.arange(n, dtype=np.float32)).reshape(-1, 1)
        y = (base + np.arange(n, dtype=np.float32)[:, None] + np.zeros((n, 3))).astype(np.float32)
        meta = pd.DataFrame({"ruta_id": [f"R{i % 2}" for i in range(n)]})
        return xh, xs, y, meta

    def test_escalador_se_ajusta_solo_con_train(self):
        train = self.crear_particion(4, 10)
        validation = self.crear_particion(2, 1000)
        pre = ajustar_preprocesador(train, self.history_features, self.static_features)
        xh_val, xs_val, y_val = transformar_particion(
            validation, pre, self.history_features, self.static_features
        )
        self.assertEqual(pre["ajustado_con"], "train")
        self.assertAlmostEqual(pre["target_log1p_mean"], float(np.log1p(train[2]).mean()), places=6)
        self.assertGreater(float(np.abs(xh_val[:, :, 0]).mean()), 1.0)
        self.assertTrue(np.isin(xh_val[:, :, 2], [0.0, 1.0]).all())
        self.assertTrue(np.isfinite(xs_val).all())
        self.assertTrue(np.isfinite(y_val).all())

    def test_inversion_objetivo(self):
        train = self.crear_particion(4, 10)
        pre = ajustar_preprocesador(train, self.history_features, self.static_features)
        _, _, y_scaled = transformar_particion(
            train, pre, self.history_features, self.static_features
        )
        recuperado = invertir_objetivo(y_scaled, pre)
        np.testing.assert_allclose(recuperado, train[2], rtol=1e-5, atol=1e-5)

    def test_modelo_entrega_cuantiles_ordenados(self):
        model = MLPRezagos(
            window_size=4, n_history=3, n_static=1, n_routes=2, horizon=3,
            quantiles=[0.05, 0.10, 0.50, 0.75, 0.90, 0.95],
            hidden_units=[16, 8], dropout=0.1,
        )
        xh = torch.randn(5, 4, 3)
        xs = torch.randn(5, 1)
        rid = torch.tensor([0, 1, 0, 1, 0])
        pred = model(xh, xs, rid)
        self.assertEqual(tuple(pred.shape), (5, 6, 3))
        self.assertTrue(torch.all(torch.diff(pred, dim=1) >= 0).item())

    def test_metricas_probabilisticas(self):
        df = pd.DataFrame({
            "real": [10.0, 20.0],
            "p05": [1.0, 5.0], "p10": [3.0, 8.0], "p50": [10.0, 18.0],
            "p75": [12.0, 22.0], "p90": [17.0, 25.0], "p95": [19.0, 28.0],
        })
        metrics = metricas_pronostico(df, [0.05, 0.10, 0.50, 0.75, 0.90, 0.95])
        self.assertEqual(metrics["n_observaciones"], 2)
        self.assertAlmostEqual(metrics["MAE"], 1.0)
        self.assertIn("Cobertura_IC80_pct", metrics)
        self.assertIn("Anchura_IC90", metrics)


if __name__ == "__main__":
    unittest.main()
