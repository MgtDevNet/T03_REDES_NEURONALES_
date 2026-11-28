import unittest
import numpy as np
from modulo1_demanda.src.mlp.recalcular_mase import calcular_mase

class TestMASE(unittest.TestCase):
    def test_mase_correcto(self):
        self.assertAlmostEqual(calcular_mase([1, 2, 3], [2, 2, 5], 2.0), 0.5)

    def test_denominador_no_positivo(self):
        with self.assertRaises(ValueError):
            calcular_mase([1], [1], 0.0)

    def test_formas_incompatibles(self):
        with self.assertRaises(ValueError):
            calcular_mase([1, 2], [1], 1.0)

if __name__ == "__main__":
    unittest.main()
