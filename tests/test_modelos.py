"""Pruebas unitarias de los modelos entrenados.

Ejecutar desde la raíz del repo:
    python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from entrenar import crear_datos_clasificacion, crear_datos_regresion  # noqa: E402
from predecir import predecir_servidor, predecir_ventas  # noqa: E402


class TestDatos(unittest.TestCase):
    def test_datos_clasificacion(self):
        datos = crear_datos_clasificacion()
        self.assertEqual(list(datos.columns), ["cpu", "ram", "disco", "fallo"])
        self.assertEqual(len(datos), 100)
        self.assertTrue(set(datos["fallo"]).issubset({0, 1}))

    def test_datos_regresion(self):
        datos = crear_datos_regresion()
        self.assertEqual(list(datos.columns), ["dia", "ventas"])
        self.assertEqual(len(datos), 90)


class TestPredicciones(unittest.TestCase):
    def test_servidor_con_carga_alta_falla(self):
        self.assertEqual(predecir_servidor(95, 90, 80), "fallo")

    def test_servidor_con_carga_baja_ok(self):
        self.assertEqual(predecir_servidor(40, 40, 40), "ok")

    def test_ventas_crecen_con_el_tiempo(self):
        self.assertGreater(predecir_ventas(120), predecir_ventas(30))

    def test_ventas_son_positivas(self):
        self.assertGreater(predecir_ventas(90), 0)


if __name__ == "__main__":
    unittest.main()
