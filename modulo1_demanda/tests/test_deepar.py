"""Pruebas unitarias del modelo y del flujo DeepAR con datos sintéticos."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from unittest.mock import patch

from modulo1_demanda.src.deepar.dataset import (
    DEFAULT_CALENDAR_FEATURES,
    construir_matrices_calendario,
    estandarizar_historia_objetivo,
    preparar_particiones_deepar,
)
from modulo1_demanda.src.deepar.model import DeepAR, negative_binomial_nll
from modulo1_demanda.src.deepar.train import (
    _construir_ensamble,
    _entrenar_semilla,
    _pronosticar_semilla,
    _evaluar_pronostico_autoregresivo,
)
import modulo1_demanda.src.deepar.comparar_deepar_glm_mlp as comparador


class TestDeepAR(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        np.random.seed(17)
        self.model = DeepAR(
            n_history=4,
            n_static=1,
            n_routes=3,
            n_past_time=2,
            n_future_time=2,
            horizon=3,
            target_index=0,
            hidden_size=12,
            num_layers=2,
            embedding_dim=4,
            dropout=0.1,
            initial_target_mean=25.0,
        )

    def crear_batch(self, n=5, horizon=3):
        x_hist = torch.randn(n, 6, 4)
        x_static = torch.randn(n, 1)
        y_raw = torch.poisson(torch.full((n, horizon), 25.0))
        y_scaled = torch.randn(n, horizon)
        route_idx = torch.randint(0, 3, (n,))
        past_time = torch.randn(n, 6, 2)
        future_time = torch.randn(n, horizon, 2)
        return x_hist, x_static, y_raw, y_scaled, route_idx, past_time, future_time

    def test_forward_y_nll_tienen_forma_y_gradientes_validos(self):
        batch = self.crear_batch()
        mu, theta = self.model(
            batch[0], batch[1], batch[4], batch[5], batch[6], batch[3]
        )
        self.assertEqual(tuple(mu.shape), (5, 3))
        self.assertEqual(tuple(theta.shape), (5, 3))
        self.assertTrue(torch.isfinite(mu).all().item())
        self.assertTrue(torch.isfinite(theta).all().item())
        self.assertTrue(torch.all(mu > 0).item())
        self.assertTrue(torch.all(theta > 0).item())

        loss = negative_binomial_nll(mu, theta, batch[2])
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(self.model.distribution_head.weight.grad)
        self.assertTrue(torch.isfinite(self.model.distribution_head.weight.grad).all().item())

    def test_preparacion_de_particiones_con_reutilizacion_del_mlp(self):
        n_history, window_size, horizon = 4, 6, 3
        history_features = [
            "pasajeros_origen", "pasajeros_transito",
            "dia_sin_registro_origen", "dia_sin_registro_transito",
        ]
        static_features = ["dist_linea_recta_km"]

        def make_part(n, origin_start, route_ids=None):
            x_hist = np.zeros((n, window_size, n_history), dtype=np.float32)
            x_hist[:, :, 0] = np.arange(n, dtype=np.float32)[:, None] + 20.0
            x_hist[:, :, 1] = 5.0
            x_static = np.full((n, 1), 30.0, dtype=np.float32)
            y = np.full((n, horizon), 25.0, dtype=np.float32)
            origins = pd.date_range(origin_start, periods=n, freq="D")
            if route_ids is None:
                route_ids = ["R1", "R2"] * (n // 2) + (["R1"] if n % 2 else [])
            meta = pd.DataFrame({
                "ruta_id": route_ids,
                "fecha_origen": origins,
                "fecha_inicio": origins + pd.Timedelta(days=1),
                "fecha_fin": origins + pd.Timedelta(days=horizon),
            })
            return x_hist, x_static, y, meta

        fake_parts = {
            "train": make_part(4, "2022-01-10"),
            "val": make_part(2, "2025-08-01", route_ids=["R3", "R3"]),
            "test": make_part(2, "2025-09-30"),
        }
        config = {
            "history_features": history_features,
            "static_features": static_features,
            "target": "pasajeros_origen",
            "window_size": window_size,
            "horizon": horizon,
            "calendar_features": DEFAULT_CALENDAR_FEATURES,
            "calendar_path": Path(__file__).resolve().parents[1] / "data" / "processed" / "calendario_diario.csv",
        }
        with patch("modulo1_demanda.src.deepar.dataset.cargar_datos", return_value=fake_parts):
            parts, route_map, preprocessor, datasets, names = preparar_particiones_deepar(config)

        self.assertEqual(route_map, {"R1": 0, "R2": 1, "__UNK__": 2})
        self.assertEqual(len(names), len(DEFAULT_CALENDAR_FEATURES))
        self.assertEqual(len(datasets["train"][0]), 8)
        self.assertTrue(torch.all(datasets["val"].tensors[4] == route_map["__UNK__"]).item())
        first = datasets["train"][0]
        expected = (np.log1p(fake_parts["train"][0][0, :, 0]) - preprocessor["target_log1p_mean"]) / preprocessor["target_log1p_scale"]
        np.testing.assert_allclose(first[0][:, 0].numpy(), expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(tuple(first[6].shape), (horizon, len(DEFAULT_CALENDAR_FEATURES)))

    def test_historia_objetivo_usa_la_misma_escala_que_decoder(self):
        raw = np.array([[[0.0, 4.0], [9.0, 2.0]]], dtype=np.float32)
        transformed = np.zeros_like(raw)
        preprocessor = {"target_log1p_mean": 1.0, "target_log1p_scale": 0.5}
        result = estandarizar_historia_objetivo(transformed, raw, 0, preprocessor)
        expected = (np.log1p(raw[:, :, 0]) - 1.0) / 0.5
        np.testing.assert_allclose(result[:, :, 0], expected, rtol=1e-6, atol=1e-6)

    def test_nll_rechaza_conteos_negativos(self):
        with self.assertRaises(ValueError):
            negative_binomial_nll(
                torch.ones(2, 3), torch.ones(2, 3), -torch.ones(2, 3)
            )

    def test_embedding_oov_se_inicializa_en_cero(self):
        model = DeepAR(
            n_history=4, n_static=1, n_routes=3, n_past_time=2,
            n_future_time=2, horizon=3, target_index=0,
            hidden_size=8, num_layers=1, embedding_dim=3,
            unknown_route_idx=2,
        )
        self.assertTrue(torch.equal(
            model.route_embedding.weight[2], torch.zeros(3)
        ))

    def test_muestreo_recursivo_y_orden_de_cuantiles(self):
        batch = self.crear_batch(n=4)
        self.model.eval()
        samples = self.model.sample_paths(
            batch[0], batch[1], batch[4], batch[5], batch[6],
            num_samples=40, target_log_mean=2.0, target_log_scale=0.8,
        )
        self.assertEqual(tuple(samples.shape), (4, 40, 3))
        self.assertTrue(torch.all(samples >= 0).item())
        quantiles = torch.tensor([0.05, 0.10, 0.50, 0.75, 0.90, 0.95])
        predicted = torch.quantile(samples, quantiles, dim=1).permute(1, 0, 2)
        self.assertTrue(torch.all(torch.diff(predicted, dim=1) >= 0).item())

    def test_matrices_calendario_alineadas(self):
        module_dir = Path(__file__).resolve().parents[1]
        calendar_path = module_dir / "data" / "processed" / "calendario_diario.csv"
        meta = pd.DataFrame({
            "fecha_origen": pd.to_datetime(["2025-09-30", "2026-02-28"]),
        })
        past, future, names = construir_matrices_calendario(
            meta, window_size=7, horizon=3,
            calendar_features=DEFAULT_CALENDAR_FEATURES,
            calendar_path=calendar_path,
        )
        self.assertEqual(past.shape, (2, 7, len(DEFAULT_CALENDAR_FEATURES)))
        self.assertEqual(future.shape, (2, 3, len(DEFAULT_CALENDAR_FEATURES)))
        self.assertEqual(names, DEFAULT_CALENDAR_FEATURES)
        self.assertTrue(np.isfinite(past).all())
        self.assertTrue(np.isfinite(future).all())

    def test_entrenamiento_reducido_y_pronostico(self):
        torch.manual_seed(19)
        n_train, n_val, n_test = 12, 4, 2
        horizon = 3

        def tensor_dataset(n):
            x_hist = torch.randn(n, 6, 4)
            x_static = torch.randn(n, 1)
            y_raw = torch.poisson(torch.full((n, horizon), 25.0))
            y_scaled = (torch.log1p(y_raw) - 3.0) / 0.8
            routes = torch.randint(0, 3, (n,))
            past = torch.randn(n, 6, 2)
            future = torch.randn(n, horizon, 2)
            idx = torch.arange(n)
            return TensorDataset(x_hist, x_static, y_raw, y_scaled, routes, past, future, idx)

        loaders = {
            "train": DataLoader(tensor_dataset(n_train), batch_size=4, shuffle=True),
            "val": DataLoader(tensor_dataset(n_val), batch_size=4),
            "test": DataLoader(tensor_dataset(n_test), batch_size=2),
        }
        cfg = {
            "learning_rate": 0.003, "weight_decay": 0.0001,
            "epochs": 2, "patience": 2, "gradient_clip": 1.0, "min_delta": 0.0,
        }
        trained, history, best_epoch, best_loss = _entrenar_semilla(
            self.model, loaders, cfg, torch.device("cpu"), seed=19
        )
        self.assertGreaterEqual(best_epoch, 1)
        self.assertTrue(np.isfinite(best_loss))
        self.assertGreaterEqual(len(history), 1)

        meta = pd.DataFrame({
            "ruta_id": ["R1", "R2"],
            "bloque_id": ["B1", "B1"],
            "ventana_test": ["W1", "W1"],
            "fecha_origen": pd.to_datetime(["2025-09-30", "2025-09-30"]),
            "fecha_inicio": pd.to_datetime(["2025-10-01", "2025-10-01"]),
            "fecha_fin": pd.to_datetime(["2025-10-03", "2025-10-03"]),
        })
        test_part = (None, None, np.full((2, horizon), 25.0, dtype=np.float32), meta)
        preprocessor = {"target_log1p_mean": 3.0, "target_log1p_scale": 0.8}
        config = {"num_samples": 30, "forecast_batch_size": 2}
        forecast = _pronosticar_semilla(
            trained, loaders["test"], test_part, config,
            [0.05, 0.10, 0.50, 0.75, 0.90, 0.95], preprocessor,
            torch.device("cpu"), seed=19,
        )
        self.assertEqual(len(forecast), 6)
        self.assertTrue(set(["p05", "p10", "p50", "p75", "p90", "p95"]).issubset(forecast.columns))
        self.assertTrue((forecast[["p05", "p10", "p50", "p75", "p90", "p95"]].diff(axis=1).iloc[:, 1:] >= 0).all().all())

    def test_consolidacion_verifica_claves_y_promedia_cuantiles(self):
        columns = ["p05", "p10", "p50", "p75", "p90", "p95"]
        with tempfile.TemporaryDirectory() as temp:
            pred_dir = Path(temp) / "pred"
            pred_dir.mkdir()
            for seed, shift in [(42, 0.0), (43, 2.0)]:
                df = pd.DataFrame({
                    "ruta_id": ["R1", "R1"],
                    "fecha": ["2025-10-01", "2025-10-02"],
                    "ventana_test": ["W1", "W1"],
                    "horizonte": [1, 2],
                    "bloque_id": ["B1", "B1"],
                    "fecha_origen": ["2025-09-30"] * 2,
                    "real": [20.0, 22.0],
                    "semilla": [seed] * 2,
                })
                for idx, col in enumerate(columns):
                    df[col] = 10.0 + idx + shift
                df.to_csv(pred_dir / f"semilla_{seed}.csv", index=False)
            output = Path(temp) / "ensamble.csv"
            ensemble = _construir_ensamble(pred_dir, [42, 43], output)
            self.assertTrue(output.is_file())
            self.assertAlmostEqual(float(ensemble.loc[0, "p50"]), 13.0)
            self.assertTrue((ensemble[columns].diff(axis=1).iloc[:, 1:] >= 0).all().all())

    def test_evaluacion_autoregresiva_validacion_reproducible(self):
        n, horizon = 4, 3
        x_hist = torch.randn(n, 6, 4)
        x_static = torch.randn(n, 1)
        y_raw = torch.poisson(torch.full((n, horizon), 25.0))
        y_scaled = torch.randn(n, horizon)
        route_idx = torch.randint(0, 3, (n,))
        past_time = torch.randn(n, 6, 2)
        future_time = torch.randn(n, horizon, 2)
        sample_idx = torch.arange(n)
        loader = DataLoader(
            TensorDataset(
                x_hist, x_static, y_raw, y_scaled, route_idx,
                past_time, future_time, sample_idx,
            ),
            batch_size=2,
            shuffle=False,
        )
        cfg = {"validation_num_samples": 8}
        preprocessor = {"target_log1p_mean": 2.0, "target_log1p_scale": 0.8}
        quantiles = [0.05, 0.10, 0.50, 0.75, 0.90, 0.95]

        first = _evaluar_pronostico_autoregresivo(
            self.model, loader, cfg, preprocessor, quantiles,
            torch.device("cpu"), seed=1234,
        )
        second = _evaluar_pronostico_autoregresivo(
            self.model, loader, cfg, preprocessor, quantiles,
            torch.device("cpu"), seed=1234,
        )
        self.assertIn("MAE_autoregresivo_validacion", first)
        self.assertIn("Pinball_P50_autoregresivo_validacion", first)
        self.assertAlmostEqual(
            first["MAE_autoregresivo_validacion"],
            second["MAE_autoregresivo_validacion"],
            places=8,
        )

    def test_comparador_glm_mlp_deepar_con_claves_pareadas(self):
        rows = []
        for route, window, date, horizon, real in [
            ("R1", "W1", "2025-10-01", 1, 10.0),
            ("R1", "W1", "2025-10-02", 2, 12.0),
            ("R2", "W2", "2025-10-31", 1, 20.0),
            ("R2", "W2", "2025-11-01", 2, 18.0),
        ]:
            row = {
                "ruta_id": route, "fecha": date, "ventana_test": window,
                "horizonte": horizon, "real": real,
            }
            for col, value in zip(
                ["p05", "p10", "p50", "p75", "p90", "p95"],
                [5.0, 7.0, 10.0, 12.0, 15.0, 17.0],
            ):
                row[f"ens_{col}"] = value
                row[f"glm_{col}"] = value + 1.0
            rows.append(row)
        reference = pd.DataFrame(rows)
        deepar = reference[["ruta_id", "fecha", "ventana_test", "horizonte", "real"]].copy()
        for col in ["p05", "p10", "p50", "p75", "p90", "p95"]:
            deepar[col] = reference[f"ens_{col}"] + 0.5

        with tempfile.TemporaryDirectory() as temp:
            temp_dir = Path(temp)
            reference_path = temp_dir / "reference.csv"
            deepar_path = temp_dir / "deepar.csv"
            reference.to_csv(reference_path, index=False)
            deepar.to_csv(deepar_path, index=False)
            with patch.object(comparador, "MODULE_DIR", temp_dir), patch.object(
                comparador, "_calcular_denominadores_mase",
                return_value=(5.0, {"R1": 5.0, "R2": 5.0}),
            ):
                outputs = comparador.run(deepar_path, reference_path)

            self.assertEqual(len(outputs["global"]), 3)
            self.assertEqual(outputs["global"]["modelo"].nunique(), 3)
            self.assertEqual(outputs["ruta"]["modelo"].nunique(), 3)
            self.assertTrue(
                (temp_dir / "results" / "deepar" / "comparacion_glm_mlp_deepar_global.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
