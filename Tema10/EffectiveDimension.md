# Tema 10: Dimensión Efectiva de Redes Neuronales Cuánticas

[Anterior: Tema 9 - Saving, Loading Models and Continuous Training](../Tema9/SavingLoadingModels.md) | [Volver al índice](../README.md) | [Siguiente: Tema 11 - Quantum Convolutional Neural Network (QCNN)](../Tema11/QCNN.md)

Evaluar si una red neuronal cuántica podrá generalizar bien sobre datos no vistos y cuántos de sus parámetros están realmente activos requiere métricas que vayan más allá del número bruto de pesos $d$. En este tema se estudian las clases `EffectiveDimension` y `LocalEffectiveDimension` de `qiskit-machine-learning`, basadas en geometría de la información y en la matriz de información de Fisher, siguiendo los trabajos de Abbas et al. (2021a, 2021b).

## Índice

1. [Dimensión efectiva global vs local](#1-dimensión-efectiva-global-vs-local)
2. [Formulación matemática y algoritmo](#2-formulación-matemática-y-algoritmo)
3. [Ejemplo 1: Dimensión efectiva global en `SamplerQNN`](#3-ejemplo-1-dimensión-efectiva-global-en-samplerqnn)
   1. [Definición de la QNN](#31-definición-de-la-qnn)
   2. [Configuración y cálculo de `EffectiveDimension`](#32-configuración-y-cálculo-de-effectivedimension)
4. [Ejemplo 2: Dimensión efectiva local antes y después de entrenar (`EstimatorQNN`)](#4-ejemplo-2-dimensión-efectiva-local-antes-y-después-de-entrenar-estimatorqnn)
   1. [Dataset y entrenamiento del clasificador](#41-dataset-y-entrenamiento-del-clasificador)
   2. [Cálculo de `LocalEffectiveDimension` entrenada vs sin entrenar](#42-cálculo-de-localeffectivedimension-entrenada-vs-sin-entrenar)
   3. [Interpretación física y estadística de los resultados](#43-interpretación-física-y-estadística-de-los-resultados)

---

## 1. Dimensión efectiva global vs local

La capacidad de un modelo estadístico para generalizar depende de la geometría de su espacio de parámetros. Dos redes con el mismo número total de parámetros $d$ pueden comportarse de manera muy distinta: si muchos parámetros apenas modifican la distribución de salida (parámetros redundantes o planos estériles), la capacidad real del modelo es mucho menor que $d$.

* **Dimensión efectiva global (`EffectiveDimension`):** analiza el **espacio completo de parámetros** $\Theta \subset \mathbb{R}^d$ promediando sobre múltiples conjuntos de pesos muestreados aleatoriamente. Evalúa la capacidad estructural intrínseca de una arquitectura QNN (su combinación de *feature map* y *ansatz*) antes de entrenarla.
* **Dimensión efectiva local (`LocalEffectiveDimension`):** restringe el análisis a la vecindad de **un único vector de pesos** $\boldsymbol{\theta}^*$ (por ejemplo, los pesos obtenidos tras entrenar el modelo). Acota directamente el error de generalización de ese modelo concreto y permite observar cómo el entrenamiento reduce la expresividad efectiva mediante regularización implícita.

La implementación numérica subyacente es la misma en ambas clases, pero `LocalEffectiveDimension` impone la restricción de aceptar exactamente un conjunto de pesos para separar claramente ambos conceptos.

---

## 2. Formulación matemática y algoritmo

Dado un modelo paramétrico $p(x, y \,|\, \boldsymbol{\theta})$ con $d$ parámetros entrenables y $n$ muestras de datos, la **matriz de información de Fisher** $F(\boldsymbol{\theta}) \in \mathbb{R}^{d \times d}$ cuantifica cuán sensible es la salida del modelo a perturbaciones infinitesimales en los parámetros:

$$F(\boldsymbol{\theta}) = \mathbb{E}_{(x, y)}\left[\nabla_{\boldsymbol{\theta}} \log p(x, y \,|\, \boldsymbol{\theta})\, \nabla_{\boldsymbol{\theta}} \log p(x, y \,|\, \boldsymbol{\theta})^T\right]$$

Para poder comparar modelos con distinta escala de gradientes, se define la matriz de Fisher normalizada $\hat{F}(\boldsymbol{\theta})$ dividiendo por su traza promedio de modo que $\frac{1}{V_{\Theta}} \int_{\Theta} \text{Tr}(\hat{F}(\boldsymbol{\theta}))\, d\boldsymbol{\theta} = d$:

$$\hat{F}_{ij}(\boldsymbol{\theta}) = d \cdot \frac{V_{\Theta}}{\int_{\Theta} \text{Tr}(F(\boldsymbol{\theta}'))\, d\boldsymbol{\theta}'} \, F_{ij}(\boldsymbol{\theta})$$

Con esta matriz normalizada, la **dimensión efectiva** $d_{\gamma, n}$ para un tamaño de dataset $n$ y una constante de escala $\gamma \in (0, 1]$ viene dada por la expresión de Abbas et al.:

$$d_{\gamma, n}(\mathcal{M}_{\Theta}) = \frac{2 \log \left( \frac{1}{V_{\Theta}} \int_{\Theta} \sqrt{\det\!\left( I_d + \frac{\gamma n}{2\pi \log n}\, \hat{F}(\boldsymbol{\theta}) \right)} \, d\boldsymbol{\theta} \right)}{\log\!\left(\frac{\gamma n}{2\pi \log n}\right)}$$

El valor de $d_{\gamma, n}$ se encuentra en el intervalo $[0, d]$. Dividirlo entre $d$ produce la **dimensión efectiva normalizada** en $[0, 1]$, que refleja qué fracción de los parámetros del circuito está activa para ese tamaño de muestra $n$.

En `qiskit-machine-learning`, el cálculo sigue cuatro pasos:

1. **Simulación Monte Carlo:** se ejecutan los pasos `forward` y `backward` de la QNN para cada par de muestras de entrada y vectores de pesos.
2. **Cálculo de la matriz de Fisher:** a partir de las salidas y los gradientes se estima $F(\boldsymbol{\theta})$ empírica.
3. **Normalización de Fisher:** se promedia sobre las entradas y se normaliza por la traza.
4. **Evaluación de la dimensión efectiva:** se evalúa la fórmula anterior para cada tamaño de dataset $n$ solicitado.

---

## 3. Ejemplo 1: Dimensión efectiva global en `SamplerQNN`

### 3.1. Definición de la QNN

Importamos las librerías y construimos una `SamplerQNN` de 3 qubits con `z_feature_map`, `real_amplitudes(3, reps=1)` (6 pesos entrenables) y función de paridad:

```python
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from qiskit.circuit.library import real_amplitudes, z_feature_map
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier
from qiskit_machine_learning.circuit.library import qnn_circuit
from qiskit_machine_learning.neural_networks import (
    EffectiveDimension,
    EstimatorQNN,
    LocalEffectiveDimension,
    SamplerQNN,
)
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.datasets import make_classification
from sklearn.preprocessing import MinMaxScaler

algorithm_globals.random_seed = 42
sampler = Sampler()
estimator = Estimator()

# Circuito de 3 qubits: z_feature_map (3 entradas) + real_amplitudes reps=1 (6 pesos)
num_qubits = 3
qc, fm_params, anz_params = qnn_circuit(
    feature_map=z_feature_map(feature_dimension=num_qubits, reps=1),
    ansatz=real_amplitudes(num_qubits, reps=1),
)

def parity(x):
    return "{:b}".format(x).count("1") % 2

qnn = SamplerQNN(
    circuit=qc,
    input_params=fm_params,
    weight_params=anz_params,
    interpret=parity,
    output_shape=2,
    sparse=False,
    sampler=sampler,
)
```

### 3.2. Configuración y cálculo de `EffectiveDimension`

Al instanciar `EffectiveDimension`, `input_samples` y `weight_samples` pueden indicarse como enteros (la clase muestrea automáticamente entradas de una normal $\mathcal{N}(0, 1)$ y pesos de una uniforme) o bien como matrices NumPy predefinidas por el usuario:

```python
# Opción A: indicar únicamente el número de muestras aleatorias
global_ed = EffectiveDimension(
    qnn=qnn,
    weight_samples=10,
    input_samples=10,
)

# Opción B: suministrar muestras explícitas de entradas y pesos
input_samples = algorithm_globals.random.normal(0, 1, size=(10, qnn.num_inputs))
weight_samples = algorithm_globals.random.uniform(0, 1, size=(10, qnn.num_weights))
global_ed = EffectiveDimension(
    qnn=qnn,
    weight_samples=weight_samples,
    input_samples=input_samples,
)

# Evaluar la dimensión efectiva para distintos tamaños de dataset n
n = [5000, 8000, 10000, 40000, 60000, 100000, 150000, 200000, 500000, 1000000]
d = qnn.num_weights  # d = 6

# Cálculo para un único tamaño n = 5000
global_eff_dim_0 = global_ed.get_effective_dimension(dataset_size=n[0])
print(f"n={n[0]} -> d_eff = {global_eff_dim_0:.4f} | normalizada = {global_eff_dim_0 / d:.4f}")
# Resultado típico: d_eff = 4.6869, normalizada = 0.7811

# Cálculo vectorial para toda la lista de tamaños n
global_eff_dim_1 = global_ed.get_effective_dimension(dataset_size=n)

plt.plot(n, np.array(global_eff_dim_1) / d)
plt.xlabel("Tamaño del dataset (n)")
plt.ylabel("Dimensión efectiva GLOBAL normalizada")
plt.show()
```

Al crecer $n$ desde $5\,000$ hasta $1\,000\,000$, la dimensión efectiva global crece progresivamente desde ~4.71 (78.5% de $d$) hasta ~5.25 (87.5% de $d$), aproximándose asintóticamente al número real de parámetros independientes del modelo.

---

## 4. Ejemplo 2: Dimensión efectiva local antes y después de entrenar (`EstimatorQNN`)

### 4.1. Dataset y entrenamiento del clasificador

Generamos un problema binario tridimensional de 50 muestras y entrenamos un `NeuralNetworkClassifier` basado en `EstimatorQNN` reutilizando el circuito `qc` de 3 qubits:

```python
num_inputs = 3
num_samples = 50

X, y = make_classification(
    n_samples=num_samples,
    n_features=num_inputs,
    n_informative=3,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=2.0,
)
X = MinMaxScaler().fit_transform(X)
y = 2 * y - 1  # Etiquetas en {-1, +1} para EstimatorQNN

estimator_qnn = EstimatorQNN(
    circuit=qc,
    input_params=fm_params,
    weight_params=anz_params,
    estimator=estimator,
)

# Guardar el punto inicial para compararlo después con los pesos entrenados
initial_point = algorithm_globals.random.random(estimator_qnn.num_weights)

objective_func_vals = []
def callback_graph(weights, obj_func_eval):
    clear_output(wait=True)
    objective_func_vals.append(obj_func_eval)
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.xlabel("Iteración")
    plt.ylabel("Función objetivo")
    plt.show()

estimator_classifier = NeuralNetworkClassifier(
    neural_network=estimator_qnn,
    optimizer=COBYLA(maxiter=80),
    initial_point=initial_point,
    callback=callback_graph,
)

estimator_classifier.fit(X, y)
print("Exactitud en entrenamiento:", estimator_classifier.score(X, y))  # ~0.92
```

### 4.2. Cálculo de `LocalEffectiveDimension` entrenada vs sin entrenar

Calculamos la dimensión efectiva local sobre el mismo dataset `X` primero con `estimator_classifier.weights` (modelo entrenado) y después con `initial_point` (modelo sin entrenar):

```python
# 1) Dimensión efectiva local del modelo ENTRENADO
trained_weights = estimator_classifier.weights
local_ed_trained = LocalEffectiveDimension(
    qnn=estimator_qnn,
    weight_samples=trained_weights,
    input_samples=X,
)
local_eff_dim_trained = local_ed_trained.get_effective_dimension(dataset_size=n)

# 2) Dimensión efectiva local del modelo SIN ENTRENAR (pesos iniciales aleatorios)
local_ed_untrained = LocalEffectiveDimension(
    qnn=estimator_qnn,
    weight_samples=initial_point,
    input_samples=X,
)
local_eff_dim_untrained = local_ed_untrained.get_effective_dimension(dataset_size=n)

# Graficar la comparación normalizada
plt.plot(n, np.array(local_eff_dim_trained) / estimator_qnn.num_weights, label="Pesos entrenados")
plt.plot(n, np.array(local_eff_dim_untrained) / estimator_qnn.num_weights, label="Pesos sin entrenar")
plt.xlabel("Tamaño del dataset (n)")
plt.ylabel("Dimensión efectiva LOCAL normalizada")
plt.legend()
plt.show()
```

Valores normalizados típicos obtenidos:

* **Sin entrenar (`initial_point`):** de `0.716` ($n = 5\,000$) a `0.818` ($n = 10^6$).
* **Entrenado (`trained_weights`):** de `0.587` ($n = 5\,000$) a `0.756` ($n = 10^6$).

### 4.3. Interpretación física y estadística de los resultados

Habitualmente la dimensión efectiva local **disminuye tras el entrenamiento**:

* Con pesos aleatorios iniciales, todos los parámetros contribuyen de forma desordenada a las variaciones de la salida, produciendo un espectro de valores propios de Fisher más disperso y una dimensión efectiva más alta (el modelo usa más grados de libertad de los necesarios).
* Durante la optimización, el modelo comprime su representación hacia un mínimo adaptado a los datos: varios parámetros pasan a estar prácticamente inactivos (autovalores pequeños en la matriz de Fisher), lo que actúa como una **regularización implícita** que reduce la dimensión efectiva local y mejora las cotas de generalización.

Conviene recordar que esta tendencia es estadística y no determinista: una inicialización aleatoria particular puede caer por azar en una región plana del paisaje y exhibir una dimensión efectiva local menor que el punto entrenado.

### Referencias

* Abbas, A., Sutter, D., Zoufal, C., Lucchi, A., Figalli, A., & Woerner, S. (2021). *The power of quantum neural networks*. Nature Computational Science, 1, 403-409. [arXiv:2011.00027](https://arxiv.org/abs/2011.00027)
* Abbas, A., Sutter, D., Figalli, A., & Woerner, S. (2021). *Effective dimension of machine learning models*. [arXiv:2112.04807](https://arxiv.org/abs/2112.04807)
* Documentación oficial: [Tutorial 10 - Effective Dimension of Qiskit Neural Networks](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/10_effective_dimension.html)
