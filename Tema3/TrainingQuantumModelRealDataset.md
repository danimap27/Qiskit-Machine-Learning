# Tema 3: Entrenamiento de un Modelo Cuántico en un Dataset Real

[Anterior: Tema 2 - Neural Network Classifier & Regressor](../Tema2/NeuralNetworkClassifierRegressor.md) | [Volver al índice](../README.md) | [Siguiente: Tema 4 - Quantum Kernel Machine Learning](../Tema4/QuantumKernelMachineLearning.md)

En este tema se pasa de conjuntos de datos sintéticos a un problema clásico real: la clasificación de las tres especies del dataset **Iris**. Se compara de forma directa un clasificador clásico (`SVC` de `scikit-learn`) frente a un Clasificador Cuántico Variacional (`VQC`), analizando tanto el uso de todas las características (4 qubits) como la reducción de dimensionalidad mediante PCA (2 qubits) y el impacto del *ansatz* elegido.

## Índice

1. [Análisis exploratorio de datos (EDA)](#1-análisis-exploratorio-de-datos-eda)
2. [Entrenamiento del modelo clásico de referencia (SVC)](#2-entrenamiento-del-modelo-clásico-de-referencia-svc)
3. [Entrenamiento del modelo cuántico (VQC con 4 características)](#3-entrenamiento-del-modelo-cuántico-vqc-con-4-características)
   1. [Mapa de características y ansatz](#31-mapa-de-características-y-ansatz)
   2. [Optimizador, primitiva y entrenamiento](#32-optimizador-primitiva-y-entrenamiento)
   3. [Hiperparámetros clave para mejorar el VQC](#33-hiperparámetros-clave-para-mejorar-el-vqc)
4. [Reducción del número de características con PCA](#4-reducción-del-número-de-características-con-pca)
   1. [SVC y VQC con `real_amplitudes` en 2 qubits](#41-svc-y-vqc-con-real_amplitudes-en-2-qubits)
   2. [Cambio de ansatz a `efficient_su2`](#42-cambio-de-ansatz-a-efficient_su2)
5. [Comparativa de resultados y análisis](#5-comparativa-de-resultados-y-análisis)

---

## 1. Análisis exploratorio de datos (EDA)

El dataset Iris de Fisher está incluido en `scikit-learn` y posee las siguientes propiedades:

* **150 muestras** perfectamente balanceadas (50 por clase).
* **4 características numéricas:** longitud y anchura del sépalo y del pétalo (en cm).
* **3 clases:** *Iris-Setosa* (0), *Iris-Versicolour* (1) e *Iris-Virginica* (2).
* **Escalas heterogéneas:** por ejemplo, la longitud del sépalo varía en $[4.3, 7.9]$ y la anchura del pétalo en $[0.1, 2.5]$.

Normalizar las características al intervalo $[0, 1]$ con `MinMaxScaler` mejora la estabilidad numérica y evita que las rotaciones cuánticas del mapa de características se saturen o pierdan periodicidad de forma desigual entre variables.

```python
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler

# Cargar el dataset Iris
iris_data = load_iris()
print(iris_data.DESCR)

features = iris_data.data
labels = iris_data.target

# Escalar todas las características al rango [0, 1]
features = MinMaxScaler().fit_transform(features)

# Inspección visual por pares de variables
df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
df["class"] = pd.Series(iris_data.target)
sns.pairplot(df, hue="class", palette="tab10")
```

En el *pairplot* se comprueba que la clase `0` (*Setosa*) es linealmente separable de las otras dos, mientras que las clases `1` y `2` presentan solapamiento en varios pares de características, sobre todo en la anchura del sépalo.

---

## 2. Entrenamiento del modelo clásico de referencia (SVC)

Dividimos los datos en un 80% para entrenamiento (120 muestras) y un 20% para prueba (30 muestras) fijando la semilla global, y entrenamos una máquina de vectores soporte (`SVC`) clásica con su configuración por defecto (kernel RBF):

```python
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

algorithm_globals.random_seed = 123

# División entrenamiento / test reproducible
train_features, test_features, train_labels, test_labels = train_test_split(
    features, labels, train_size=0.8, random_state=algorithm_globals.random_seed
)

# Entrenar SVC clásico por defecto
svc = SVC()
svc.fit(train_features, train_labels)

train_score_c4 = svc.score(train_features, train_labels)
test_score_c4 = svc.score(test_features, test_labels)

print(f"SVC clásico (train): {train_score_c4:.2f}")  # 0.99
print(f"SVC clásico (test):  {test_score_c4:.2f}")   # 0.97
```

El modelo clásico alcanza un 99% en entrenamiento y un 97% en test, estableciendo la cota de referencia para los experimentos cuánticos.

---

## 3. Entrenamiento del modelo cuántico (VQC con 4 características)

Un `VQC` opera en dos etapas cuánticas consecutivas antes de la medición:

1. **Codificación de datos (*feature map* / *data embedding*):** proyecta cada vector clásico $\mathbf{x} \in \mathbb{R}^d$ en un estado cuántico $|\phi(\mathbf{x})\rangle$ en un espacio de Hilbert de dimensión $2^n$. Este paso no existe en el aprendizaje automático clásico.
2. **Circuito variacional (*ansatz*):** aplica un bloque unitario parametrizado $U(\boldsymbol{\theta})$ análogo a las capas de pesos de una red neuronal. Sus parámetros $\boldsymbol{\theta}$ se optimizan de forma clásica para minimizar la función de pérdida sobre las etiquetas.

### 3.1. Mapa de características y ansatz

Usamos `zz_feature_map` con `feature_dimension = 4` (un qubit por característica) y `reps = 1`, junto con el *ansatz* `real_amplitudes` de 4 qubits y `reps = 3`. Como `real_amplitudes` coloca una capa de puertas $R_y$ por cada repetición más una capa final, genera $4 \times (3 + 1) = 16$ parámetros entrenables ($\theta_0, \dots, \theta_{15}$).

```python
from qiskit.circuit.library import real_amplitudes, zz_feature_map

num_features = features.shape[1]  # 4 características -> 4 qubits

# Mapa de características ZZ (parámetros de entrada x[0]..x[3])
feature_map = zz_feature_map(feature_dimension=num_features, reps=1)
feature_map.decompose().draw(output="mpl", style="clifford", fold=20)

# Ansatz variacional con amplitudes reales (16 pesos entrenables)
ansatz = real_amplitudes(num_qubits=num_features, reps=3)
ansatz.decompose().draw(output="mpl", style="clifford", fold=20)
```

### 3.2. Optimizador, primitiva y entrenamiento

Elegimos `COBYLA` con un máximo de 100 iteraciones porque no exige evaluar gradientes cuánticos por cada parámetro, acelerando considerablemente la simulación en 4 qubits. Usamos `StatevectorSampler` como primitiva local:

```python
import time
from IPython.display import clear_output
from matplotlib import pyplot as plt
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_machine_learning.optimizers import COBYLA

optimizer = COBYLA(maxiter=100)
sampler = Sampler()

objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)

def callback_graph(weights, obj_func_eval):
    clear_output(wait=True)
    objective_func_vals.append(obj_func_eval)
    plt.title("Valor de la función objetivo por iteración")
    plt.xlabel("Iteración")
    plt.ylabel("Función objetivo")
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.show()

# Instanciar el VQC
vqc = VQC(
    sampler=sampler,
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
    callback=callback_graph,
)

# Entrenar midiendo el tiempo transcurrido
objective_func_vals = []
start = time.time()
vqc.fit(train_features, train_labels)
elapsed = time.time() - start
print(f"Tiempo de entrenamiento: {round(elapsed)} s")

# Evaluar en entrenamiento y test
train_score_q4 = vqc.score(train_features, train_labels)
test_score_q4 = vqc.score(test_features, test_labels)

print(f"VQC 4 qubits (train): {train_score_q4:.2f}")  # ~0.64 (con 100 iteraciones)
print(f"VQC 4 qubits (test):  {test_score_q4:.2f}")   # ~0.57
```

### 3.3. Hiperparámetros clave para mejorar el VQC

El rendimiento del `VQC` depende directamente de tres decisiones de diseño:

* **Profundidad y arquitectura (`reps`, *feature map* y *ansatz*):** aumentar `reps` introduce más entrelazamiento y más pesos entrenables. Esto incrementa la expresividad, pero encarece el entrenamiento y aumenta el riesgo de sobreajuste o mesetas estériles (*barren plateaus*).
* **Elección del optimizador:** pasar a un optimizador basado en gradientes como `L_BFGS_B` o `SLSQP` suele mejorar la convergencia en simulación exacta, a costa de multiplicar las ejecuciones de circuito en cada paso (dos evaluaciones extra por parámetro con *parameter-shift*).
* **Inicialización (`initial_point`):** la superficie de pérdida de los circuitos variacionales no es convexa. Probar varias inicializaciones aleatorias o heurísticas suele evitar mínimos locales pobres.

---

## 4. Reducción del número de características con PCA

En dispositivos NISQ reales, el número de características del dataset suele superar los qubits disponibles con baja tasa de error. Una estrategia habitual consiste en comprimir primero las variables clásicamente mediante Análisis de Componentes Principales (PCA).

En este experimento proyectamos las 4 variables de Iris a 2 componentes principales (2 qubits). Esto permite visualizar todo el espacio en 2D y reducir drásticamente el tiempo de entrenamiento:

```python
from sklearn.decomposition import PCA

# Reducir de 4 a 2 características con PCA
features_pca = PCA(n_components=2).fit_transform(features)

plt.rcParams["figure.figsize"] = (6, 6)
sns.scatterplot(x=features_pca[:, 0], y=features_pca[:, 1], hue=labels, palette="tab10")

# Nueva partición train/test con la misma semilla
train_features_2, test_features_2, train_labels_2, test_labels_2 = train_test_split(
    features_pca, labels, train_size=0.8, random_state=algorithm_globals.random_seed
)
```

### 4.1. SVC y VQC con `real_amplitudes` en 2 qubits

Reentrenamos el `SVC` clásico y un `VQC` de 2 qubits con `real_amplitudes(num_qubits=2, reps=3)` y 40 iteraciones de `COBYLA`:

```python
# 1) Referencia clásica en 2 dimensiones
svc.fit(train_features_2, train_labels_2)
train_score_c2 = svc.score(train_features_2, train_labels_2)  # 0.97
test_score_c2 = svc.score(test_features_2, test_labels_2)     # 0.90

# 2) VQC de 2 qubits con real_amplitudes
num_features_2 = features_pca.shape[1]
feature_map_2 = zz_feature_map(feature_dimension=num_features_2, reps=1)
ansatz_ra = real_amplitudes(num_qubits=num_features_2, reps=3)

vqc_ra = VQC(
    sampler=sampler,
    feature_map=feature_map_2,
    ansatz=ansatz_ra,
    optimizer=COBYLA(maxiter=40),
    callback=callback_graph,
)

objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)
start = time.time()
vqc_ra.fit(train_features_2, train_labels_2)
print(f"Tiempo (2 qubits, real_amplitudes): {round(time.time() - start)} s")

train_score_q2_ra = vqc_ra.score(train_features_2, train_labels_2)  # ~0.53
test_score_q2_ra = vqc_ra.score(test_features_2, test_labels_2)     # ~0.43
```

Con `real_amplitudes` la función objetivo se aplana pronto y la exactitud cae de forma notable respecto a la versión de 4 características.

### 4.2. Cambio de ansatz a `efficient_su2`

Para comprobar la sensibilidad a la arquitectura del circuito variacional, sustituimos `real_amplitudes` (que solo usa rotaciones $R_y$, generando amplitudes estrictamente reales) por `efficient_su2` (que combina rotaciones $R_y$ y $R_z$ con entrelazamiento, explorando fases complejas en la esfera de Bloch):

```python
from qiskit.circuit.library import efficient_su2

# Ansatz más expresivo con rotaciones Ry y Rz en cada capa
ansatz_su2 = efficient_su2(num_qubits=num_features_2, reps=3)

vqc_su2 = VQC(
    sampler=sampler,
    feature_map=feature_map_2,
    ansatz=ansatz_su2,
    optimizer=COBYLA(maxiter=40),
    callback=callback_graph,
)

objective_func_vals = []
start = time.time()
vqc_su2.fit(train_features_2, train_labels_2)
print(f"Tiempo (2 qubits, efficient_su2): {round(time.time() - start)} s")

train_score_q2_eff = vqc_su2.score(train_features_2, train_labels_2)  # ~0.65
test_score_q2_eff = vqc_su2.score(test_features_2, test_labels_2)     # ~0.63
```

---

## 5. Comparativa de resultados y análisis

Resultados de referencia del tutorial con `StatevectorSampler` y los hiperparámetros anteriores:

| Modelo | Características (qubits) | Exactitud Train | Exactitud Test | Tiempo aprox. |
| --- | :---: | :---: | :---: | :---: |
| `SVC` clásico (RBF) | 4 | 0.99 | 0.97 | < 1 s |
| `VQC` + `real_amplitudes` | 4 | 0.64 | 0.57 | ~160 s |
| `SVC` clásico (RBF) | 2 (PCA) | 0.97 | 0.90 | < 1 s |
| `VQC` + `real_amplitudes` | 2 (PCA) | 0.53 | 0.43 | ~43 s |
| `VQC` + `efficient_su2` | 2 (PCA) | 0.65 | 0.63 | ~48 s |

Observaciones técnicas relevantes:

1. **Brecha frente al clásico:** en datasets tabulares pequeños y bien estructurados como Iris, los algoritmos clásicos maduros (`SVC`) superan con claridad en precisión y velocidad a los clasificadores cuánticos simulados.
2. **Compromiso entre compresión y precisión:** reducir características con PCA recorta el tiempo de simulación en casi un factor de 4, pero suele degradar el rendimiento al perder información. Conviene conservar todas las variables siempre que el número de qubits y el presupuesto computacional lo permitan.
3. **Impacto del *ansatz*:** sustituir `real_amplitudes` por `efficient_su2` eleva el test score de 0.43 a 0.63 con el mismo número de iteraciones y casi el mismo tiempo, llegando incluso a superar al `VQC` de 4 qubits con `real_amplitudes`. En QML, la selección de hiperparámetros y de la arquitectura del circuito resulta tan determinante como en el aprendizaje profundo clásico.
4. **Buena práctica metodológica:** en evaluación rigurosa, tanto `MinMaxScaler` como `PCA` deben ajustarse (`fit`) únicamente sobre el conjunto de entrenamiento y aplicarse (`transform`) al de test para evitar fuga de datos (*data leakage*).

### Referencias

* Documentación oficial: [Tutorial 02a - Training a Quantum Model on a Real Dataset](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/02a_training_a_quantum_model_on_a_real_dataset.html)
* Qiskit Circuit Library: [N-local circuits (`real_amplitudes`, `efficient_su2`, `zz_feature_map`)](https://quantum.cloud.ibm.com/docs/api/qiskit/circuit_library)
