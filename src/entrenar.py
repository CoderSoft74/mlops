"""Entrena dos modelos simples con scikit-learn.

1. Clasificación: predice si un servidor fallará (1) o estará ok (0),
   a partir de cpu, ram y disco.
2. Regresión: predice las ventas de un día futuro, a partir del número de día.
"""
import json
import random
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RAIZ = Path(__file__).resolve().parent.parent


def crear_datos_clasificacion() -> pd.DataFrame:
    """Datos de práctica: cpu/ram/disco altos => fallo=1, bajos => fallo=0."""
    random.seed(42)
    filas = []
    for _ in range(100):
        cpu = random.randint(10, 100)
        ram = random.randint(10, 100)
        disco = random.randint(10, 100)
        fallo = 1 if (cpu + ram + disco) / 3 > 70 else 0
        filas.append({"cpu": cpu, "ram": ram, "disco": disco, "fallo": fallo})
    return pd.DataFrame(filas)


def crear_datos_regresion() -> pd.DataFrame:
    """Datos de práctica: ventas que crecen unos 50 por día, con ruido."""
    random.seed(42)
    filas = []
    for dia in range(90):
        ventas = 8000 + dia * 50 + random.randint(-1000, 1000)
        filas.append({"dia": dia, "ventas": ventas})
    return pd.DataFrame(filas)


def entrenar() -> dict:
    (RAIZ / "datos").mkdir(exist_ok=True)
    (RAIZ / "modelos").mkdir(exist_ok=True)

    # --- Clasificación ---
    datos = crear_datos_clasificacion()
    datos.to_csv(RAIZ / "datos" / "servidores.csv", index=False, sep=";")
    X = datos[["cpu", "ram", "disco"]].values  # entradas
    y = datos["fallo"]                  # respuesta que queremos predecir
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clasificador = DecisionTreeClassifier(random_state=42)
    clasificador.fit(X_ent, y_ent)      # fit = entrenar
    exactitud = accuracy_score(y_prueba, clasificador.predict(X_prueba))
    joblib.dump(clasificador, RAIZ / "modelos" / "clasificador.joblib")

    # --- Regresión ---
    ventas = crear_datos_regresion()
    ventas.to_csv(RAIZ / "datos" / "ventas.csv", index=False, sep=";")
    Xv = ventas[["dia"]].values
    yv = ventas["ventas"]
    Xv_ent, Xv_prueba, yv_ent, yv_prueba = train_test_split(
        Xv, yv, test_size=0.2, random_state=42
    )
    regresor = LinearRegression()
    regresor.fit(Xv_ent, yv_ent)
    error = mean_absolute_error(yv_prueba, regresor.predict(Xv_prueba))
    joblib.dump(regresor, RAIZ / "modelos" / "regresor_ventas.joblib")

    metricas = {
        "clasificacion_accuracy": round(float(exactitud), 4),
        "regresion_error_medio_absoluto": round(float(error), 2),
    }
    (RAIZ / "modelos" / "metricas.json").write_text(
        json.dumps(metricas, indent=2), encoding="utf-8"
    )
    return metricas


if __name__ == "__main__":
    print(entrenar())
