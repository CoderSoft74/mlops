# Modelo simple de clasificación y regresión con scikit-learn

Repo de práctica de MLOps: entrena dos modelos simples, los guarda con
`joblib`, permite predecir desde la terminal y trae pruebas unitarias.

## Qué hace cada modelo

1. **Clasificación** (`DecisionTreeClassifier`): con `cpu`, `ram` y `disco`
   predice si un servidor fallará (`fallo`) o estará bien (`ok`).
2. **Regresión** (`LinearRegression`): con el número de `dia` predice las
   `ventas` de ese día.

Los datos son de práctica, generados en el propio código con semilla fija
(`random.seed(42)`), así el resultado es siempre el mismo. No son datos
reales de producción.

## Estructura

```
mlops-modelo/
├── README.md
├── requirements.txt
├── datos/
│   ├── servidores.csv        # datos de clasificación (separador ;)
│   └── ventas.csv            # datos de regresión (separador ;)
├── modelos/
│   ├── clasificador.joblib   # modelo de clasificación entrenado
│   ├── regresor_ventas.joblib
│   └── metricas.json         # accuracy y error medio del entrenamiento
├── src/
│   ├── entrenar.py           # crea los datos, entrena y guarda los modelos
│   └── predecir.py           # carga los modelos y predice
└── tests/
    └── test_modelos.py       # pruebas unitarias (unittest)
```

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
# 1. Entrar al repo
cd mlops

# 2. Crear y activar un entorno virtual (opcional, recomendado)
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Entrenar los modelos (genera datos/, modelos/ y metricas.json)
python3 src/entrenar.py

# 5. Predecir
python3 src/predecir.py servidor 95 90 80   # -> fallo
python3 src/predecir.py servidor 40 40 40   # -> ok
python3 src/predecir.py ventas 120          # -> ventas estimadas del día 120

# 6. Ejecutar las pruebas unitarias
python3 -m unittest discover -s tests -v
```

En Ubuntu, si `pip install` falla por el entorno gestionado por el sistema,
usa el entorno virtual del paso 2 o instala los paquetes del sistema:
`sudo apt install -y python3-sklearn python3-pandas python3-joblib`.

## Conceptos, línea por línea

- `import` trae una herramienta ya hecha (pandas, scikit-learn, joblib).
- `X` son las entradas (cpu/ram/disco, o el día); `y` es la respuesta que
  queremos predecir (fallo, o ventas).
- `train_test_split` separa los datos: una parte para entrenar y otra,
  que el modelo nunca vio, para medir si acierta de verdad.
- `.fit(X, y)` entrena: el modelo aprende el patrón de los datos.
- `.predict(...)` predice con datos nuevos. El doble corchete `[[95, 90, 80]]`
  es una tabla de una fila: scikit-learn siempre espera una tabla, no un
  número suelto.
- `accuracy` es la fracción de aciertos en clasificación (0.95 = 19 de 20).
- En regresión se mide el error medio absoluto: en promedio, cuánto se
  equivoca la predicción de ventas.
- `joblib.dump` guarda el modelo entrenado en un archivo y `joblib.load`
  lo vuelve a cargar para predecir sin reentrenar. La versión de
  scikit-learn al cargar debe coincidir con la de al guardar; por eso en
  Docker se fija la versión en el `Dockerfile`.

## Frase de entrevista

Español: Entreno un modelo de clasificación y uno de regresión con
scikit-learn, los guardo con joblib y los pruebo con pruebas unitarias.

English B1: I train a classification model and a regression model with
scikit-learn, save them with joblib and test them with unit tests.
