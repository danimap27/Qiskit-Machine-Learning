# Tema 7: Pegasos Quantum Support Vector Classifier (PegasosQSVC)

[Anterior: Tema 6 - Torch Connector and Hybrid QNNs](../Tema6/TorchConnectorHybridQNNs.md) | [Volver al índice](../README.md) | [Siguiente: Tema 8 - Quantum Kernel Training](../Tema8/QuantumKernelTraining.md)

En el [Tema 4](../Tema4/QuantumKernelMachineLearning.md) se entrenó `QSVC` resolviendo el problema dual de optimización cuadrática de las SVM mediante `scikit-learn`, lo que exige evaluar toda la matriz kernel de tamaño $m \times m$ ($\mathcal{O}(m^2)$ evaluaciones del circuito cuántico para $m$ muestras de entrenamiento). En este tema se presenta **PegasosQSVC**, una alternativa basada en el algoritmo **Pegasos** (*Primal Estimated sub-GrAdient SOlver for SVM*, Shalev-Shwartz et al., 2011) que resuelve el problema primal con subgradiente estocástico y escala de forma independiente del tamaño total del conjunto de entrenamiento.

## Índice

1. [Fundamentos de Pegasos y comparación con `QSVC`](#1-fundamentos-de-pegasos-y-comparación-con-qsvc)
2. [Generación y preprocesado del dataset](#2-generación-y-preprocesado-del-dataset)
3. [Hiperparámetros clave: $\tau$ y $C$](#3-hiperparámetros-clave-tau-y-c)
4. [Construcción del kernel cuántico y entrenamiento de `PegasosQSVC`](#4-construcción-del-kernel-cuántico-y-entrenamiento-de-pegasosqsvc)
5. [Visualización de la frontera de decisión](#5-visualización-de-la-frontera-de-decisión)
6. [Cuándo elegir `PegasosQSVC` frente a `QSVC`](#6-cuándo-elegir-pegasosqsvc-frente-a-qsvc)

---

## 1. Fundamentos de Pegasos y comparación con `QSVC`

El objetivo primal regularizado de una SVM con pérdida bisagra (*hinge loss*) sobre un conjunto de $m$ muestras $\{(\mathbf{x}_i, y_i)\}_{i=1}^{m}$ con $y_i \in \{-1, +1\}$ es:

$$\min_{\mathbf{w}} \, \frac{\lambda}{2}\|\mathbf{w}\|^2 + \frac{1}{m}\sum_{i=1}^{m} \max\Big(0,\, 1 - y_i \langle \mathbf{w}, \phi(\mathbf{x}_i) \rangle\Big)$$

En lugar de calcular la matriz de Gram completa $K \in \mathbb{R}^{m \times m}$ y resolver el dual cuadrático, **Pegasos** ejecuta exactamente $\tau$ pasos de descenso por subgradiente estocástico:

1. En el paso $t \in \{1, \dots, \tau\}$, escoge aleatoriamente una única muestra $(\mathbf{x}_{i_t}, y_{i_t})$.
2. Comprueba si el margen actual incumple la restricción usando solo el subconjunto de vectores soporte acumulados hasta el instante $t$ (evaluando $K(\mathbf{x}_{i_t}, \mathbf{x}_j)$ únicamente para los $j$ con contador $\alpha_j > 0$).
3. Si la muestra viola el margen, incrementa su multiplicador entero $\alpha_{i_t} \leftarrow \alpha_{i_t} + 1$.

En consecuencia, el número de evaluaciones del kernel cuántico durante el entrenamiento queda acotado por $\mathcal{O}(\min(m, \tau) \cdot \tau)$ y **no depende del tamaño total $m$ del dataset** cuando $m \gg \tau$. Para conjuntos grandes, `PegasosQSVC` entrena considerablemente más rápido que `QSVC` y funciona como reemplazo directo compatible con la API de `scikit-learn`.

---

## 2. Generación y preprocesado del dataset

Generamos 20 muestras bidimensionales agrupadas en 2 centros con `make_blobs`, escalamos las características al intervalo $[0, \pi]$ (rango adecuado para codificación por rotación) y reservamos 15 muestras para entrenamiento y 5 para test:

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Dataset sintético de 2 clases en 2D
features, labels = make_blobs(
    n_samples=20,
    n_features=2,
    centers=2,
    random_state=3,
    shuffle=True,
)

# Escalar al intervalo [0, pi] para codificación en puertas de rotación
features = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(features)

# Partición entrenamiento (15) / test (5)
train_features, test_features, train_labels, test_labels = train_test_split(
    features, labels, train_size=15, shuffle=False
)
```

---

## 3. Hiperparámetros clave: $\tau$ y $C$

Además del `quantum_kernel`, `PegasosQSVC` se controla mediante dos hiperparámetros principales:

* **`num_steps` ($\tau$):** número exacto de pasos estocásticos ejecutados durante `.fit()`. El algoritmo **no implementa criterio de parada temprana (*early stopping*)**, por lo que siempre recorre las $\tau$ iteraciones completas.
* **`C` (regularización):** constante positiva inversamente proporcional a la fuerza de la regularización ($\lambda \propto 1/C$).
  * Valores pequeños de $C$ penalizan más la norma de los pesos y ayudan a prevenir el sobreajuste cuando las clases tienen ruido o solapamiento.
  * Valores grandes de $C$ son preferibles cuando los datos son separables en el espacio de características cuántico. En Pegasos, además, un $C$ grande hace que muchos pasos resulten triviales al saturarse rápido el margen, lo que reduce el número efectivo de evaluaciones del kernel y acelera el entrenamiento.

```python
num_qubits = 2  # Igual al número de características
tau = 100       # Número fijo de pasos de entrenamiento
C = 1000        # Parámetro de regularización (datos bien separables)
```

---

## 4. Construcción del kernel cuántico y entrenamiento de `PegasosQSVC`

Definimos el kernel de fidelidad con `z_feature_map` (rotaciones de fase sin entrelazamiento entre qubits, suficiente para este problema separable), `ComputeUncompute` y `StatevectorSampler`, y entrenamos `PegasosQSVC`:

```python
from qiskit.circuit.library import z_feature_map
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms import PegasosQSVC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.utils import algorithm_globals

algorithm_globals.random_seed = 12345

# Kernel cuántico basado en z_feature_map
sampler = Sampler()
fidelity = ComputeUncompute(sampler=sampler)
feature_map = z_feature_map(feature_dimension=num_qubits, reps=1)
qkernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)

# Instanciar, entrenar y evaluar PegasosQSVC
pegasos_qsvc = PegasosQSVC(quantum_kernel=qkernel, C=C, num_steps=tau)
pegasos_qsvc.fit(train_features, train_labels)

pegasos_score = pegasos_qsvc.score(test_features, test_labels)
print(f"PegasosQSVC test score: {pegasos_score}")  # 1.0
```

---

## 5. Visualización de la frontera de decisión

Creamos una rejilla sobre $[-\text{margin}, \pi + \text{margin}]^2$, predecimos la clase de cada punto de la malla y superponemos las muestras de entrenamiento y prueba:

```python
import matplotlib.pyplot as plt

# Construir rejilla bidimensional
grid_step = 0.2
margin = 0.2
grid_x, grid_y = np.meshgrid(
    np.arange(-margin, np.pi + margin, grid_step),
    np.arange(-margin, np.pi + margin, grid_step),
)

# Predecir etiqueta para cada punto de la rejilla
meshgrid_features = np.column_stack((grid_x.ravel(), grid_y.ravel()))
meshgrid_colors = pegasos_qsvc.predict(meshgrid_features).reshape(grid_x.shape)

# Dibujar regiones de decisión y muestras
plt.figure(figsize=(5, 5))
plt.pcolormesh(grid_x, grid_y, meshgrid_colors, cmap="RdBu", shading="auto")

plt.scatter(
    train_features[:, 0][train_labels == 0],
    train_features[:, 1][train_labels == 0],
    marker="s", facecolors="w", edgecolors="r", label="A train",
)
plt.scatter(
    train_features[:, 0][train_labels == 1],
    train_features[:, 1][train_labels == 1],
    marker="o", facecolors="w", edgecolors="b", label="B train",
)
plt.scatter(
    test_features[:, 0][test_labels == 0],
    test_features[:, 1][test_labels == 0],
    marker="s", facecolors="r", edgecolors="r", label="A test",
)
plt.scatter(
    test_features[:, 0][test_labels == 1],
    test_features[:, 1][test_labels == 1],
    marker="o", facecolors="b", edgecolors="b", label="B test",
)

plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
plt.title("Clasificación con PegasosQSVC")
plt.show()
```

---

## 6. Cuándo elegir `PegasosQSVC` frente a `QSVC`

| Aspecto | `QSVC` | `PegasosQSVC` |
| --- | --- | --- |
| Formulación | Problema dual cuadrático (`libsvm` / `sklearn`) | Problema primal por subgradiente estocástico |
| Evaluaciones del kernel en `fit` | $\mathcal{O}(m^2)$ (matriz completa) | $\mathcal{O}(\min(m, \tau) \cdot \tau)$, independiente de $m$ si $m \gg \tau$ |
| Clasificación multiclase | Soportada (uno contra uno / resto) | Solo clasificación binaria |
| Parada temprana | Convergencia por tolerancia dual | Fija: siempre ejecuta exactamente $\tau$ pasos |
| Escenario recomendado | Datasets pequeños/medianos o multiclase | Datasets binarios grandes donde calcular $K_{m \times m}$ es prohibitivo |

### Referencias

* Shalev-Shwartz, S., Singer, Y., Srebro, N., & Cotter, A. (2011). *Pegasos: Primal Estimated sub-GrAdient SOlver for SVM*. Mathematical Programming, 127(1), 3-30. [PDF](https://home.ttic.edu/~nati/Publications/PegasosMPB.pdf)
* Documentación oficial: [Tutorial 07 - Pegasos Quantum Support Vector Classifier](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/07_pegasos_qsvc.html)
