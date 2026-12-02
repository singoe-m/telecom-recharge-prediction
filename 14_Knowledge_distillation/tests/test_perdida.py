"""Prueba unitaria requerida para la equivalencia de la pérdida; cero ajustes."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'soporte'))
from perdida_kd import verificar_equivalencia

class TestPerdidaKD(unittest.TestCase):
    def test_valores_y_gradientes(self):
        resultados=verificar_equivalencia()
        self.assertEqual(len(resultados),6)
        self.assertTrue(all(r['estado']=='PASS' for r in resultados))

if __name__=='__main__':unittest.main()
