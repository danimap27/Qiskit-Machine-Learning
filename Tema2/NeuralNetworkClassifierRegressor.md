# Tema 2: Neural Network Classifier & Regressor

[Anterior: Tema 1 - Quantum Neural Networks](../Tema1/QuantumNeuralNetworks.md) | [Volver al índice](../README.md) | [Siguiente: Tema 3 - Training a Quantum Model on a Real Dataset](../Tema3/TrainingQuantumModelRealDataset.md)

En el Tema 1 se presentaron `EstimatorQNN` y `SamplerQNN` como bloques computacionales sin estado ni bucle de entrenamiento propio. En este tema se incorporan esas redes dentro de algoritmos entrenables de aprendizaje supervisado en `qiskit-machine-learning`: `NeuralNetworkClassifier` y `NeuralNetworkRegressor`, así como sus variantes preconfiguradas de alto nivel, `VQC` (*Variational Quantum Classifier*) y `VQR` (*Variational Quantum Regressor*).

## Índice

1. [Importaciones y configuración inicial](#1-importaciones-y-configuración-inicial)
2. [Clasificación](#2-clasificación)
   1. [Generación del dataset binario](#21-generación-del-dataset-binario)
   2. [Función de callback para monitorizar el entrenamiento](#22-función-de-callback-para-monitorizar-el-entrenamiento)
   3. [Clasificación con `EstimatorQNN`](#23-clasificación-con-estimatorqnn)
   4. [Clasificación con `SamplerQNN`](#24-clasificación-con-samplerqnn)
   5. [Variational Quantum Classifier (`VQC`)](#25-variational-quantum-classifier-vqc)
   6. [Clasificación multiclase con `VQC`](#26-clasificación-multiclase-con-vqc)
3. [Regresión](#3-regresión)
   1. [Generación del dataset de regresión](#31-generación-del-dataset-de-regresión)
   2. [Regresión con `EstimatorQNN` y `NeuralNetworkRegressor`](#32-regresión-con-estimatorqnn-y-neuralnetworkregressor)
   3. [Regresión con `VQR` (Variational Quantum Regressor)](#33-regresión-con-vqr-variational-quantum-regressor)
4. [Resumen de arquitectura y formatos de etiquetas](#4-resumen-de-arquitectura-y-formatos-de-etiquetas)

---

## 1. Importaciones y configuración inicial

El código usa la API moderna de Qiskit 2.x (`real_amplitudes`, `zz_feature_map`, `qnn_circuit`, `StatevectorEstimator` y `StatevectorSampler`):

```python
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms.classifiers import (
    NeuralNetworkClassifier,
    VQC,
)
from qiskit_machine_learning.algorithms.regressors import (
    NeuralNetworkRegressor,
    VQR,
)
from qiskit_machine_learning.circuit.library import qnn_circuit
from qiskit_machine_learning.neural_networks import EstimatorQNN, SamplerQNN
from qiskit_machine_learning.optimizers import COBYLA, L_BFGS_B
from qiskit_machine_learning.utils import algorithm_globals

# Semilla global para garantizar reproducibilidad
algorithm_globals.random_seed = 42
```

La utilidad `qnn_circuit` simplifica la composición de un mapa de características (*feature map*) y un *ansatz*, devolviendo directamente la tupla `(qc, fm_params, anz_params)` con los parámetros de entrada y de peso ya separados.

---

## 2. Clasificación

### 2.1. Generación del dataset binario

Construimos un conjunto sintético linealmente separable de 20 puntos en $[-1, 1]^2$, separados por la diagonal $x_0 + x_1 = 0$. Preparamos las etiquetas en tres formatos distintos según lo que exige cada modelo:

* `y`: etiquetas en $\{-1, +1\}$ para `EstimatorQNN`.
* `y01`: etiquetas enteras en $\{0, 1\}$ para `SamplerQNN` con paridad.
* `y_one_hot`: codificación *one-hot* en $\{(1, 0), (0, 1)\}$ para `VQC` con entropía cruzada.

```python
num_inputs = 2
num_samples = 20

# Generar muestras aleatorias en [-1, 1]^2
X = 2 * algorithm_globals.random.random([num_samples, num_inputs]) - 1

# Etiquetas según el signo de x_0 + x_1
y01 = 1 * (np.sum(X, axis=1) >= 0)  # en {0, 1}
y = 2 * y01 - 1                      # en {-1, +1}

# Codificación one-hot para VQC
y_one_hot = np.zeros((num_samples, 2))
for i in range(num_samples):
    y_one_hot[i, y01[i]] = 1

# Visualizar el conjunto de datos y la frontera de decisión real
for x, y_target in zip(X, y):
    if y_target == 1:
        plt.plot(x[0], x[1], "bo")
    else:
        plt.plot(x[0], x[1], "go")
plt.plot([-1, 1], [1, -1], "--", color="black")
plt.show()
```

### 2.2. Función de callback para monitorizar el entrenamiento

Tanto `NeuralNetworkClassifier` como `NeuralNetworkRegressor` aceptan un parámetro `callback` con la firma `(weights, obj_func_eval)`. En cada iteración del optimizador recibe los pesos actuales y el valor de la función objetivo, lo que permite graficar la convergencia en tiempo real:

```python
objective_func_vals = []

def callback_graph(weights, obj_func_eval):
    clear_output(wait=True)
    objective_func_vals.append(obj_func_eval)
    plt.title("Valor de la función objetivo por iteración")
    plt.xlabel("Iteración")
    plt.ylabel("Función objetivo")
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.show()
```

### 2.3. Clasificación con `EstimatorQNN`

En este esquema, `EstimatorQNN` devuelve un único valor esperado en $[-1, +1]$ (observable $Z^{\otimes n}$ por defecto). El signo de la salida determina la clase predicha en $\{-1, +1\}$, por lo que esta configuración sirve únicamente para clasificación binaria.

```python
# Construir el circuito con zz_feature_map y real_amplitudes por defecto (2 qubits)
qc, fm_params, anz_params = qnn_circuit(num_qubits=2)
qc.draw("mpl", style="clifford")

# Crear la QNN con StatevectorEstimator
estimator = Estimator()
estimator_qnn = EstimatorQNN(
    circuit=qc,
    input_params=fm_params,
    weight_params=anz_params,
    estimator=estimator,
)

# Comprobar una evaluación forward inicial (salida en [-1, +1])
sample_out = estimator_qnn.forward(
    X[0, :], algorithm_globals.random.random(estimator_qnn.num_weights)
)
print("Salida forward inicial:", sample_out)  # aprox. [[0.24998863]]
```

Instanciamos `NeuralNetworkClassifier` con el optimizador libre de gradientes `COBYLA`, entrenamos con `.fit(X, y)` y evaluamos la exactitud con `.score(X, y)`:

```python
# Instanciar el clasificador
estimator_classifier = NeuralNetworkClassifier(
    estimator_qnn,
    optimizer=COBYLA(maxiter=60),
    callback=callback_graph,
)

# Entrenar el modelo
objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
estimator_classifier.fit(X, y)
plt.rcParams["figure.figsize"] = (6, 4)

# Evaluar exactitud sobre el conjunto de datos (aprox. 0.80)
print("Score EstimatorQNN:", estimator_classifier.score(X, y))

# Predecir y marcar con círculo rojo los puntos mal clasificados
y_predict = estimator_classifier.predict(X)
for x, y_target, y_p in zip(X, y, y_predict):
    plt.plot(x[0], x[1], "bo" if y_target == 1 else "go")
    if y_target != y_p:
        plt.scatter(x[0], x[1], s=200, facecolors="none", edgecolors="r", linewidths=2)
plt.plot([-1, 1], [1, -1], "--", color="black")
plt.show()

# Inspeccionar los 8 pesos entrenados del ansatz real_amplitudes (reps=3 por defecto)
print("Pesos entrenados:", estimator_classifier.weights)
```

### 2.4. Clasificación con `SamplerQNN`

Al usar `SamplerQNN` dentro de `NeuralNetworkClassifier`, la red devuelve un vector de probabilidades de dimensión $d$ (el número de clases). Para proyectar las cadenas de bits muestreadas a $\{0, 1\}$ empleamos la función de paridad y fijamos `output_shape = 2`.

```python
# Circuito con zz_feature_map por defecto y ansatz real_amplitudes de 1 repetición (4 pesos)
qc, fm_params, anz_params = qnn_circuit(
    ansatz=real_amplitudes(num_inputs, reps=1)
)

# Función de interpretación: paridad del número de unos en binario
def parity(x):
    return "{:b}".format(x).count("1") % 2

output_shape = 2  # Número de clases

# Construir la SamplerQNN
sampler = Sampler()
sampler_qnn = SamplerQNN(
    circuit=qc,
    input_params=fm_params,
    weight_params=anz_params,
    interpret=parity,
    output_shape=output_shape,
    sampler=sampler,
)

# Construir y entrenar el clasificador con etiquetas en {0, 1}
sampler_classifier = NeuralNetworkClassifier(
    neural_network=sampler_qnn,
    optimizer=COBYLA(maxiter=30),
    callback=callback_graph,
)

objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
sampler_classifier.fit(X, y01)
plt.rcParams["figure.figsize"] = (6, 4)

# Evaluar exactitud (aprox. 0.55 con solo 1 repetición y 30 iteraciones)
print("Score SamplerQNN:", sampler_classifier.score(X, y01))

# Consultar los 4 pesos aprendidos
print("Pesos entrenados:", sampler_classifier.weights)
```

Al fijar `reps=1` en el *ansatz*, el circuito contiene la mitad de parámetros (4 en lugar de 8), lo que acelera cada iteración pero reduce la capacidad expresiva del modelo.

### 2.5. Variational Quantum Classifier (`VQC`)

`VQC` es una subclase especializada de `NeuralNetworkClassifier` que encapsula internamente una `SamplerQNN`, aplica automáticamente el mapeo de paridad (extendido a múltiples clases cuando hace falta) y utiliza por defecto la pérdida de entropía cruzada (`CrossEntropyLoss`):

$$\mathcal{L}_{\text{CE}}(\mathbf{y}, \hat{\mathbf{p}}) = -\sum_{c=1}^{C} y_c \log(\hat{p}_c)$$

Acepta tanto etiquetas en formato *one-hot* como etiquetas enteras o categóricas (cadenas de texto), encargándose de codificarlas y decodificarlas de forma transparente.

```python
# Definir mapa de características y ansatz explícitamente
feature_map = zz_feature_map(num_inputs)
ansatz = real_amplitudes(num_inputs, reps=1)

# Instanciar VQC con pérdida cross_entropy
vqc = VQC(
    feature_map=feature_map,
    ansatz=ansatz,
    loss="cross_entropy",
    optimizer=COBYLA(maxiter=30),
    callback=callback_graph,
    sampler=sampler,
)

# Entrenar y evaluar con etiquetas one-hot
objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
vqc.fit(X, y_one_hot)
plt.rcParams["figure.figsize"] = (6, 4)

# Exactitud aproximada: 0.70
print("Score VQC binario:", vqc.score(X, y_one_hot))

# Visualizar predicciones
y_predict = vqc.predict(X)
for x, y_target, y_p in zip(X, y_one_hot, y_predict):
    plt.plot(x[0], x[1], "bo" if y_target[0] == 1 else "go")
    if not np.all(y_target == y_p):
        plt.scatter(x[0], x[1], s=200, facecolors="none", edgecolors="r", linewidths=2)
plt.plot([-1, 1], [1, -1], "--", color="black")
plt.show()
```

### 2.6. Clasificación multiclase con `VQC`

`VQC` soporta problemas con más de dos clases y etiquetas categóricas directamente (sin convertirlas manualmente a *one-hot*). Generamos un dataset de 3 clases con `make_classification` de `scikit-learn` y escalamos las características a $[0, 1]$:

```python
from sklearn.datasets import make_classification
from sklearn.preprocessing import MinMaxScaler

# Dataset sintético: 10 muestras, 2 características, 3 clases bien separadas
X_mc, y_mc = make_classification(
    n_samples=10,
    n_features=2,
    n_classes=3,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=2.0,
    random_state=algorithm_globals.random_seed,
)
X_mc = MinMaxScaler().fit_transform(X_mc)

# Convertir las etiquetas numéricas a cadenas categóricas ("A", "B", "C")
y_cat = np.empty(y_mc.shape, dtype=str)
y_cat[y_mc == 0] = "A"
y_cat[y_mc == 1] = "B"
y_cat[y_mc == 2] = "C"

# Configurar VQC de forma mínima pasando solo num_qubits
vqc_mc = VQC(
    num_qubits=2,
    optimizer=COBYLA(maxiter=30),
    callback=callback_graph,
    sampler=sampler,
)

# Entrenar y evaluar
objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
vqc_mc.fit(X_mc, y_cat)
plt.rcParams["figure.figsize"] = (6, 4)

print("Score VQC multiclase:", vqc_mc.score(X_mc, y_cat))  # aprox. 0.70
print("Predicciones:", vqc_mc.predict(X_mc))
print("Etiquetas reales:", y_cat)
```

Cuando solo se indica `num_qubits`, `VQC` selecciona automáticamente un `zz_feature_map` y un `real_amplitudes` adecuados para esa dimensión.

---

## 3. Regresión

### 3.1. Generación del dataset de regresión

Construimos 20 puntos ruidosos tomados de la función $f(x) = \sin(x)$ en el intervalo $[-\pi, \pi]$, con ruido uniforme $\varepsilon \in [-0.2, 0.2]$:

```python
num_samples = 20
eps = 0.2
lb, ub = -np.pi, np.pi

# Rejilla densa para trazar la curva real
X_ = np.linspace(lb, ub, num=50).reshape(50, 1)
f = lambda x: np.sin(x)

# Muestras de entrenamiento con ruido
X_reg = (ub - lb) * algorithm_globals.random.random([num_samples, 1]) + lb
y_reg = f(X_reg[:, 0]) + eps * (2 * algorithm_globals.random.random(num_samples) - 1)

plt.plot(X_, f(X_), "r--", label="sin(x)")
plt.plot(X_reg, y_reg, "bo", label="Datos con ruido")
plt.legend()
plt.show()
```

### 3.2. Regresión con `EstimatorQNN` y `NeuralNetworkRegressor`

Como $\sin(x) \in [-1, 1]$, coincide exactamente con el rango del valor esperado de un observable de Pauli en un solo qubit. Si aplicamos $R_y(x)$ como mapa de características y $R_y(\theta)$ como *ansatz* sobre $|0\rangle$, el estado final es $R_y(x + \theta)|0\rangle$ y el valor esperado de $Z$ vale:

$$\langle 0 | R_y^\dagger(x + \theta)\, Z \, R_y(x + \theta) | 0 \rangle = \cos(x + \theta)$$

Para $\theta = -\frac{\pi}{2} \approx -1.5708$, se cumple $\cos(x - \frac{\pi}{2}) = \sin(x)$, por lo que un único parámetro entrenable basta para ajustar la curva con gran precisión.

```python
# Mapa de características de 1 qubit
param_x = Parameter("x")
feature_map = QuantumCircuit(1, name="fm")
feature_map.ry(param_x, 0)

# Ansatz de 1 qubit con un único peso entrenable
param_y = Parameter("y")
ansatz = QuantumCircuit(1, name="vf")
ansatz.ry(param_y, 0)

# Componer el circuito QNN
qc_reg, fm_params, anz_params = qnn_circuit(
    feature_map=feature_map, ansatz=ansatz
)

# Crear EstimatorQNN (observable Z por defecto)
regression_estimator_qnn = EstimatorQNN(
    circuit=qc_reg,
    input_params=fm_params,
    weight_params=anz_params,
    estimator=estimator,
)

# Instanciar NeuralNetworkRegressor con error cuadrático y L-BFGS-B (basado en gradientes)
regressor = NeuralNetworkRegressor(
    neural_network=regression_estimator_qnn,
    loss="squared_error",
    optimizer=L_BFGS_B(maxiter=5),
    callback=callback_graph,
)

# Entrenar el regresor
objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
regressor.fit(X_reg, y_reg)
plt.rcParams["figure.figsize"] = (6, 4)

# Coeficiente R^2 sobre entrenamiento (aprox. 0.974)
print("R^2 NeuralNetworkRegressor:", regressor.score(X_reg, y_reg))
# El peso converge cerca de -pi/2 (-1.5338)
print("Peso aprendido:", regressor.weights)

# Graficar la curva real, los puntos y la predicción del modelo
plt.plot(X_, f(X_), "r--", label="sin(x)")
plt.plot(X_reg, y_reg, "bo", label="Muestras")
plt.plot(X_, regressor.predict(X_), "g-", label="Predicción QNN")
plt.legend()
plt.show()
```

### 3.3. Regresión con `VQR` (Variational Quantum Regressor)

`VQR` es la contraparte de alto nivel de `VQC` para regresión. Envuelve automáticamente una `EstimatorQNN` y usa la pérdida cuadrática (`L2Loss`) por defecto para minimizar el error cuadrático medio entre predicciones y objetivos:

```python
# Instanciar VQR directamente a partir del feature_map y el ansatz
vqr = VQR(
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=L_BFGS_B(maxiter=5),
    callback=callback_graph,
    estimator=estimator,
)

# Entrenar
objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
vqr.fit(X_reg, y_reg)
plt.rcParams["figure.figsize"] = (6, 4)

# Evaluar R^2 (aprox. 0.978)
print("R^2 VQR:", vqr.score(X_reg, y_reg))

# Graficar el ajuste final
plt.plot(X_, f(X_), "r--", label="sin(x)")
plt.plot(X_reg, y_reg, "bo", label="Muestras")
plt.plot(X_, vqr.predict(X_), "g-", label="Predicción VQR")
plt.legend()
plt.show()
```

---

## 4. Resumen de arquitectura y formatos de etiquetas

| Algoritmo | QNN interna | Tarea | Formato de etiquetas `y` | Pérdida por defecto |
| --- | --- | --- | --- | --- |
| `NeuralNetworkClassifier` + `EstimatorQNN` | `EstimatorQNN` | Clasificación binaria | $\{-1, +1\}$ | `squared_error` (`L2Loss`) |
| `NeuralNetworkClassifier` + `SamplerQNN` | `SamplerQNN` + `interpret` | Binaria / multiclase | $\{0, 1, \dots, C-1\}$ o *one-hot* | `squared_error` (`L2Loss`) |
| `VQC` | `SamplerQNN` (paridad automática) | Binaria / multiclase | *One-hot*, enteros o cadenas categóricas | `cross_entropy` |
| `NeuralNetworkRegressor` + `EstimatorQNN` | `EstimatorQNN` | Regresión | Valores continuos en $[-1, 1]$ | `squared_error` (`L2Loss`) |
| `VQR` | `EstimatorQNN` automática | Regresión | Valores continuos en $[-1, 1]$ | `squared_error` (`L2Loss`) |

### Consejos prácticos sobre optimizadores

* **Optimizadores sin gradientes (`COBYLA`, `SPSA`):** requieren menos evaluaciones del circuito por iteración y toleran mejor el ruido de muestreo en hardware cuántico, aunque suelen necesitar más iteraciones para converger.
* **Optimizadores con gradientes (`L_BFGS_B`, `SLSQP`):** aprovechan el *backward pass* de la QNN y convergen en muy pocas iteraciones en simulación exacta (`StatevectorEstimator`), pero su coste por paso crece linealmente con el número de parámetros entrenables.

### Referencias

* Documentación oficial: [Tutorial 02 - Neural Network Classifier & Regressor](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/02_neural_network_classifier_and_regressor.html)
