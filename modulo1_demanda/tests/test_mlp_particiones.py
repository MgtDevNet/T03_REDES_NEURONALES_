"""Pruebas unitarias de ventanas directas y separación temporal del MLP."""
import unittest

import numpy as np
import pandas as pd

from modulo1_demanda.src.features import construir_ventanas, particionar_ventanas


class TestParticionesMLP(unittest.TestCase):
    @staticmethod
    def crear_bloque(inicio: str, fin: str, bloque: str) -> pd.DataFrame:
        fechas = pd.date_range(inicio, fin, freq="D")
        n = len(fechas)
        return pd.DataFrame(
            {
                "ruta_id": "RUTA_TEST",
                "bloque_id": bloque,
                "fecha": fechas,
                "pasajeros_origen": np.arange(n, dtype=np.float32) + 10,
                "pasajeros_transito": np.arange(n, dtype=np.float32),
                "dia_sin_registro_origen": np.zeros(n, dtype=np.int8),
                "dia_sin_registro_transito": np.zeros(n, dtype=np.int8),
                "dist_linea_recta_km": np.full(n, 25.0, dtype=np.float32),
            }
        )

    def test_particiones_usan_todo_el_horizonte_objetivo(self):
        df = pd.concat(
            [
                self.crear_bloque("2025-01-01", "2025-11-29", "B2_2025"),
                self.crear_bloque("2026-01-01", "2026-03-30", "B3_2026"),
            ],
            ignore_index=True,
        )
        _, _, _, meta = construir_ventanas(
            df=df,
            window_size=10,
            horizon=30,
            history_features=[
                "pasajeros_origen",
                "pasajeros_transito",
                "dia_sin_registro_origen",
                "dia_sin_registro_transito",
            ],
            static_features=["dist_linea_recta_km"],
            stride=7,
            origin_dates=["2025-09-30", "2025-10-30", "2026-02-28"],
        )
        split = {
            "train_periods": [
                {"start": "2025-01-01", "end": "2025-07-31"},
            ],
            "validation": {"start": "2025-08-01", "end": "2025-09-30"},
            "test_windows": [
                {
                    "name": "W1_Oct2025_Receso",
                    "origin": "2025-09-30",
                    "start": "2025-10-01",
                    "end": "2025-10-30",
                },
                {
                    "name": "W2_Nov2025_Puentes",
                    "origin": "2025-10-30",
                    "start": "2025-10-31",
                    "end": "2025-11-29",
                },
                {
                    "name": "W3_Mar2026_Reciente",
                    "origin": "2026-02-28",
                    "start": "2026-03-01",
                    "end": "2026-03-30",
                },
            ],
        }
        parts = particionar_ventanas(meta, split, horizon=30)

        train = parts["train"][1]
        val = parts["val"][1]
        test = parts["test"][1]

        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)
        self.assertEqual(set(test["ventana_test"]), {
            "W1_Oct2025_Receso",
            "W2_Nov2025_Puentes",
            "W3_Mar2026_Reciente",
        })
        self.assertTrue((train["fecha_inicio"] >= "2025-01-01").all())
        self.assertTrue((train["fecha_fin"] <= "2025-07-31").all())
        self.assertTrue((val["fecha_inicio"] >= "2025-08-01").all())
        self.assertTrue((val["fecha_fin"] <= "2025-09-30").all())
        self.assertFalse(set(val["fecha_origen"]) & set(test["fecha_origen"]))
        self.assertEqual(
            set(test["fecha_origen"].dt.strftime("%Y-%m-%d")),
            {"2025-09-30", "2025-10-30", "2026-02-28"},
        )

    def test_conserva_huecos_historicos_pero_descarta_huecos_futuros(self):
        df = self.crear_bloque("2025-01-01", "2025-04-30", "B2_2025")
        df.loc[df["fecha"] == pd.Timestamp("2025-03-15"), "dia_sin_registro_origen"] = 1
        _, _, _, meta = construir_ventanas(
            df,
            window_size=10,
            horizon=30,
            history_features=["pasajeros_origen", "dia_sin_registro_origen"],
            stride=1,
        )
        # El 15 de marzo cae en el horizonte futuro para orígenes del 13 de febrero
        # al 14 de marzo, pero puede aparecer en la historia desde el 15 de marzo.
        self.assertFalse(
            (
                (meta["fecha_origen"] >= "2025-02-13")
                & (meta["fecha_origen"] <= "2025-03-14")
            ).any()
        )
        self.assertIn(pd.Timestamp("2025-03-15"), set(meta["fecha_origen"]))


if __name__ == "__main__":
    unittest.main()
