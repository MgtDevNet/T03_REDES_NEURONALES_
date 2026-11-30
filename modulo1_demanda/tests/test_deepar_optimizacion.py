"""Pruebas unitarias del espacio de búsqueda y objetivo Optuna de DeepAR."""
from __future__ import annotations

import importlib.util
import unittest

HAS_OPTUNA = importlib.util.find_spec("optuna") is not None

if HAS_OPTUNA:
    from modulo1_demanda.src.deepar.optimizar import (
        _objetivo_pinball,
        _sugerir_hiperparametros,
        _validar_rangos,
    )


class TrialDeterminista:
    def suggest_int(self, name, low, high, step=1, log=False):
        return int(low)

    def suggest_float(self, name, low, high, step=None, log=False):
        return float(low)


@unittest.skipUnless(HAS_OPTUNA, "optuna es opcional y no está instalado en este entorno")
class TestOptimizacionDeepAR(unittest.TestCase):
    def setUp(self):
        self.ranges = {
            "hidden_size": {"type": "int", "low": 32, "high": 256},
            "num_layers": {"type": "int", "low": 1, "high": 3},
            "embedding_dim": {"type": "int", "low": 4, "high": 64},
            "dropout": {"type": "float", "low": 0.0, "high": 0.4},
            "learning_rate": {"type": "float", "low": 1e-5, "high": 5e-3, "log": True},
            "weight_decay": {"type": "float", "low": 1e-7, "high": 1e-2, "log": True},
            "batch_size": {"type": "int", "low": 64, "high": 512},
            "window_size": {"type": "int", "low": 28, "high": 112},
            "gradient_clip": {"type": "float", "low": 0.5, "high": 5.0},
        }

    def test_rangos_completos_validos(self):
        _validar_rangos(self.ranges)

    def test_sugerencias_respetan_tipo_y_limites(self):
        params = _sugerir_hiperparametros(TrialDeterminista(), self.ranges)
        self.assertEqual(params["window_size"], 28)
        self.assertEqual(params["batch_size"], 64)
        self.assertIsInstance(params["hidden_size"], int)
        self.assertIsInstance(params["num_layers"], int)
        self.assertIsInstance(params["embedding_dim"], int)
        self.assertIsInstance(params["dropout"], float)
        self.assertIsInstance(params["learning_rate"], float)
        self.assertIsInstance(params["gradient_clip"], float)

    def test_objetivo_es_promedio_de_pinball_por_cuantil(self):
        metrics = {
            "Pinball_P05_autoregresivo_validacion": 1.0,
            "Pinball_P10_autoregresivo_validacion": 2.0,
            "Pinball_P50_autoregresivo_validacion": 3.0,
        }
        score = _objetivo_pinball(metrics, [0.05, 0.10, 0.50])
        self.assertAlmostEqual(score, 2.0)

    def test_objetivo_rechaza_metricas_faltantes(self):
        with self.assertRaises(KeyError):
            _objetivo_pinball(
                {"Pinball_P50_autoregresivo_validacion": 2.0}, [0.05, 0.50]
            )

    def test_rango_invalido_se_rechaza(self):
        with self.assertRaises(ValueError):
            _validar_rangos({"window_size": {"type": "int", "low": 112, "high": 28}})


if __name__ == "__main__":
    unittest.main()
