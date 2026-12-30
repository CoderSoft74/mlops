"""Usa los modelos ya entrenados para predecir.

Ejemplos:
    python3 src/predecir.py servidor 95 90 80
    python3 src/predecir.py ventas 120
"""
import sys
from pathlib import Path

import joblib

RAIZ = Path(__file__).resolve().parent.parent


def predecir_servidor(cpu: float, ram: float, disco: float) -> str:
    modelo = joblib.load(RAIZ / "modelos" / "clasificador.joblib")
    resultado = modelo.predict([[cpu, ram, disco]])[0]
    return "fallo" if resultado == 1 else "ok"


def predecir_ventas(dia: int) -> float:
    modelo = joblib.load(RAIZ / "modelos" / "regresor_ventas.joblib")
    return float(modelo.predict([[dia]])[0])


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "servidor":
        cpu, ram, disco = (float(v) for v in sys.argv[2:5])
        print(predecir_servidor(cpu, ram, disco))
    elif len(sys.argv) >= 3 and sys.argv[1] == "ventas":
        print(round(predecir_ventas(int(sys.argv[2])), 2))
    else:
        print(__doc__)
