# Tema 4: Quantum Kernel Machine Learning

[Anterior: Tema 3 - Training a Quantum Model on a Real Dataset](../Tema3/TrainingQuantumModelRealDataset.md) | [Volver al índice](../README.md) | [Siguiente: Tema 5 - PyTorch qGAN Implementation](../Tema5/PyTorchQGAN.md)

En este tema se estudia cómo definir kernels cuánticos en `qiskit-machine-learning` y cómo integrarlos en algoritmos de clasificación supervisada (`SVC` y `QSVC`), agrupamiento no supervisado (*Spectral Clustering*) y extracción de características (*Kernel PCA*). Todos los ejemplos se basan en el trabajo seminal de Havlíček et al. (2019), *Supervised learning with quantum-enhanced feature spaces*.

## Índice

1. [Fundamentos teóricos](#1-fundamentos-teóricos)
   1. [Métodos kernel en Machine Learning](#11-métodos-kernel-en-machine-learning)
   2. [Funciones kernel](#12-funciones-kernel)
   3. [Kernels cuánticos de fidelidad](#13-kernels-cuánticos-de-fidelidad)
2. [Clasificación con kernels cuánticos](#2-clasificación-con-kernels-cuánticos)
   1. [Dataset ad hoc](#21-dataset-ad-hoc)
   2. [Definición de `FidelityQuantumKernel`](#22-definición-de-fidelityquantumkernel)
   3. [Clasificación con `SVC` de scikit-learn](#23-clasificación-con-svc-de-scikit-learn)
   4. [Clasificación con `QSVC`](#24-clasificación-con-qsvc)
   5. [Comparativa de clasificadores](#25-comparativa-de-clasificadores)
3. [Clustering espectral con kernel cuántico](#3-clustering-espectral-con-kernel-cuántico)
4. [Kernel Principal Component Analysis (Kernel PCA)](#4-kernel-principal-component-analysis-kernel-pca)
5. [Resumen y algoritmos compatibles](#5-resumen-y-algoritmos-compatibles)

---

## 1. Fundamentos teóricos

### 1.1. Métodos kernel en Machine Learning

Muchos conjuntos de datos no son linealmente separables en su espacio de entrada original, pero sí lo son al proyectarlos en un espacio de características de mayor dimensión. Los métodos kernel explotan el denominado **truco del kernel** (*kernel trick*): calculan productos internos en ese espacio de alta dimensión sin tener que representar explícitamente las coordenadas proyectadas.

Su aplicación más conocida son las Máquinas de Vectores Soporte (**SVM**), que buscan hiperplanos de separación de margen máximo en el espacio de características. Los kernels también se emplean en tareas no supervisadas como **Spectral Clustering**, donde las muestras se modelan como nodos de un grafo ponderado por similitudes y el agrupamiento se formula como un problema de partición de grafos.

### 1.2. Funciones kernel

Una función kernel $k$ mide la similitud entre dos vectores de entrada $\vec{x}_i, \vec{x}_j \in \mathbb{R}^n$ mediante el producto interno de sus imágenes bajo una aplicación $f: \mathbb{R}^n \to \mathbb{R}^m$:

$$k(\vec{x}_i, \vec{x}_j) = \langle f(\vec{x}_i), f(\vec{x}_j) \rangle$$

Sobre un conjunto finito de $N$ muestras, la función kernel queda completamente determinada por la matriz simétrica y semidefinida positiva de Gram $K \in \mathbb{R}^{N \times N}$:

$$K_{ij} = k(\vec{x}_i, \vec{x}_j)$$

### 1.3. Kernels cuánticos de fidelidad

En *Quantum Kernel Machine Learning*, la transformación $f$ se sustituye por un mapa de características cuántico $\mathcal{U}_{\Phi}(\vec{x})$ que prepara el estado cuántico $|\phi(\vec{x})\rangle = \mathcal{U}_{\Phi}(\vec{x})|0\rangle^{\otimes n}$ en un espacio de Hilbert de dimensión $2^n$. El **kernel cuántico de fidelidad** se define como el solapamiento al cuadrado entre dos estados cuánticos:

$$K_{ij} = \left| \langle \phi(\vec{x}_i) | \phi(\vec{x}_j) \rangle \right|^2 = \left| \langle 0^{\otimes n} | \mathcal{U}_{\Phi}^\dagger(\vec{x}_i)\,\mathcal{U}_{\Phi}(\vec{x}_j) | 0^{\otimes n} \rangle \right|^2$$

En hardware o simulador cuántico, esta entrada $K_{ij}$ se estima con el circuito de **cómputo y descómputo** (*Compute-Uncompute*): se prepara $|\phi(\vec{x}_j)\rangle$, se aplica la inversa $\mathcal{U}_{\Phi}^\dagger(\vec{x}_i)$ y se mide la probabilidad de volver al estado $|0^{\otimes n}\rangle$.

Una ventaja clave de este enfoque es que el ordenador cuántico solo se utiliza para estimar la matriz $K$, mientras que el problema de optimización (por ejemplo, el programa cuadrático convexo de la SVM) se resuelve de forma clásica y garantiza óptimo global sin sufrir *barren plateaus* variacionales.

Fijamos la semilla global antes de los ejemplos:

```python
from qiskit_machine_learning.utils import algorithm_globals

algorithm_globals.random_seed = 12345
```

---

## 2. Clasificación con kernels cuánticos

### 2.1. Dataset ad hoc

El *dataset ad hoc* introducido por Havlíček et al. está construido específicamente a partir de un mapa de características ZZ de 2 qubits, de modo que resulta completamente separable en el espacio de Hilbert cuántico pero muy difícil de separar linealmente en el espacio original.

```python
import matplotlib.pyplot as plt
import numpy as np
from qiskit_machine_learning.datasets import ad_hoc_data

adhoc_dimension = 2
train_features, train_labels, test_features, test_labels, adhoc_total = ad_hoc_data(
    training_size=20,
    test_size=5,
    n=adhoc_dimension,
    gap=0.3,
    plot_data=False,
    one_hot=False,
    include_sample_total=True,
)
```

Funciones auxiliares para visualizar los puntos de entrenamiento y test sobre el fondo real de clases en $[0, 2\pi]^2$:

```python
def plot_features(ax, features, labels, class_label, marker, face, edge, label):
    ax.scatter(
        features[np.where(labels[:] == class_label), 0],
        features[np.where(labels[:] == class_label), 1],
        marker=marker,
        facecolors=face,
        edgecolors=edge,
        label=label,
    )

def plot_dataset(train_features, train_labels, test_features, test_labels, adhoc_total):
    plt.figure(figsize=(5, 5))
    plt.ylim(0, 2 * np.pi)
    plt.xlim(0, 2 * np.pi)
    plt.imshow(
        np.asmatrix(adhoc_total).T,
        interpolation="nearest",
        origin="lower",
        cmap="RdBu",
        extent=[0, 2 * np.pi, 0, 2 * np.pi],
    )
    plot_features(plt, train_features, train_labels, 0, "s", "w", "b", "A train")
    plot_features(plt, train_features, train_labels, 1, "o", "w", "r", "B train")
    plot_features(plt, test_features, test_labels, 0, "s", "b", "w", "A test")
    plot_features(plt, test_features, test_labels, 1, "o", "r", "w", "B test")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
    plt.title("Ad hoc dataset")
    plt.show()

plot_dataset(train_features, train_labels, test_features, test_labels, adhoc_total)
```

### 2.2. Definición de `FidelityQuantumKernel`

Instanciamos el kernel mediante `FidelityQuantumKernel`, que recibe:

1. `feature_map`: circuito `zz_feature_map` de 2 qubits, 2 repeticiones y entrelazamiento lineal.
2. `fidelity`: subrutina `ComputeUncompute` respaldada por una primitiva `Sampler` (`StatevectorSampler`). Si no se pasan `fidelity` ni `sampler`, se crean automáticamente las instancias de referencia.

```python
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute

adhoc_feature_map = zz_feature_map(
    feature_dimension=adhoc_dimension,
    reps=2,
    entanglement="linear",
)

sampler = Sampler()
fidelity = ComputeUncompute(sampler=sampler)

adhoc_kernel = FidelityQuantumKernel(
    fidelity=fidelity,
    feature_map=adhoc_feature_map,
)
```

### 2.3. Clasificación con `SVC` de scikit-learn

`SVC` admite kernels personalizados de dos formas equivalentes:

**Opción A: Kernel como función invocable (*callable*)**

Se pasa el método `adhoc_kernel.evaluate` directamente al parámetro `kernel`:

```python
from sklearn.svm import SVC

adhoc_svc = SVC(kernel=adhoc_kernel.evaluate)
adhoc_svc.fit(train_features, train_labels)

adhoc_score_callable = adhoc_svc.score(test_features, test_labels)
print(f"SVC (callable) test score: {adhoc_score_callable}")  # 1.0
```

**Opción B: Matriz kernel precalculada (`kernel="precomputed"`)**

Precomputar las matrices de entrenamiento $K_{\text{train}} \in \mathbb{R}^{N_{\text{train}} \times N_{\text{train}}}$ y de prueba $K_{\text{test}} \in \mathbb{R}^{N_{\text{test}} \times N_{\text{train}}}$ permite inspeccionarlas, guardarlas en disco y reutilizarlas con varios modelos clásicos sin volver a ejecutar circuitos cuánticos:

```python
# Evaluar matriz simétrica de entrenamiento y matriz rectangular de test
adhoc_matrix_train = adhoc_kernel.evaluate(x_vec=train_features)
adhoc_matrix_test = adhoc_kernel.evaluate(x_vec=test_features, y_vec=train_features)

# Visualizar ambas matrices de Gram
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].imshow(np.asmatrix(adhoc_matrix_train), interpolation="nearest", origin="upper", cmap="Blues")
axs[0].set_title("Matriz kernel de entrenamiento")
axs[1].imshow(np.asmatrix(adhoc_matrix_test), interpolation="nearest", origin="upper", cmap="Reds")
axs[1].set_title("Matriz kernel de test")
plt.show()

# Ajustar SVC con kernel precalculado
adhoc_svc_pre = SVC(kernel="precomputed")
adhoc_svc_pre.fit(adhoc_matrix_train, train_labels)

adhoc_score_precomputed = adhoc_svc_pre.score(adhoc_matrix_test, test_labels)
print(f"SVC (precomputed) test score: {adhoc_score_precomputed}")  # 1.0
```

### 2.4. Clasificación con `QSVC`

`qiskit-machine-learning` ofrece `QSVC`, una subclase directa de `sklearn.svm.SVC` que recibe el objeto `quantum_kernel` directamente y gestiona la evaluación internamente:

```python
from qiskit_machine_learning.algorithms import QSVC

qsvc = QSVC(quantum_kernel=adhoc_kernel)
qsvc.fit(train_features, train_labels)

qsvc_score = qsvc.score(test_features, test_labels)
print(f"QSVC test score: {qsvc_score}")  # 1.0
```

### 2.5. Comparativa de clasificadores

| Modelo de clasificación | Exactitud en Test |
| --- | :---: |
| `SVC` con kernel *callable* (`evaluate`) | 1.00 |
| `SVC` con matriz precalculada | 1.00 |
| `QSVC` | 1.00 |

Los tres enfoques alcanzan un 100% de exactitud porque el mapa de características `zz_feature_map` coincide con la estructura que genera el dataset *ad hoc*.

---

## 3. Clustering espectral con kernel cuántico

En aprendizaje no supervisado no disponemos de etiquetas durante el ajuste ni necesitamos conjunto de test. Generamos el dataset *ad hoc* con una separación más amplia (`gap=0.6`) y calculamos la matriz de afinidad mediante `FidelityQuantumKernel`.

En `SpectralClustering` de `scikit-learn` usamos `affinity="precomputed"` pasándole la matriz cuántica ya evaluada, y medimos la calidad de los clústeres recuperados con la **Información Mutua Normalizada** (NMI, entre 0 y 1) comparándolos a posteriori con las etiquetas reales:

```python
from sklearn.cluster import SpectralClustering
from sklearn.metrics import normalized_mutual_info_score

# Generar 25 muestras por clase (50 en total) sin conjunto de test
train_features_cl, train_labels_cl, _, _, adhoc_total_cl = ad_hoc_data(
    training_size=25,
    test_size=0,
    n=2,
    gap=0.6,
    plot_data=False,
    one_hot=False,
    include_sample_total=True,
)

# Instanciar el kernel cuántico y precomputar la matriz de afinidad
adhoc_feature_map_cl = zz_feature_map(feature_dimension=2, reps=2, entanglement="linear")
adhoc_kernel_cl = FidelityQuantumKernel(fidelity=fidelity, feature_map=adhoc_feature_map_cl)
adhoc_matrix_cl = adhoc_kernel_cl.evaluate(x_vec=train_features_cl)

# Agrupar en 2 clústeres usando la matriz de afinidad cuántica
adhoc_spectral = SpectralClustering(n_clusters=2, affinity="precomputed")
cluster_labels = adhoc_spectral.fit_predict(adhoc_matrix_cl)

# Evaluar concordancia con las etiquetas reales mediante NMI (~0.73)
cluster_score = normalized_mutual_info_score(cluster_labels, train_labels_cl)
print(f"Clustering NMI score: {cluster_score:.4f}")
```

---

## 4. Kernel Principal Component Analysis (Kernel PCA)

El análisis de componentes principales con kernel (`KernelPCA`) proyecta los datos a las direcciones de máxima varianza en el espacio de características inducido por el kernel. En este experimento no buscamos reducir dimensiones (mantenemos `n_components=2`), sino transformar las coordenadas a un espacio donde un modelo lineal simple (`LogisticRegression`) pueda separar las clases.

Comparamos un kernel clásico gaussiano (`"rbf"`) frente al kernel cuántico precomputado (`"precomputed"`):

```python
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import LogisticRegression

# Dataset ad hoc con gap=0.6, 25 muestras/clase de train y 10 de test
train_f, train_l, test_f, test_l, adhoc_tot = ad_hoc_data(
    training_size=25,
    test_size=10,
    n=2,
    gap=0.6,
    plot_data=False,
    one_hot=False,
    include_sample_total=True,
)

# Calcular matrices de Gram cuánticas
feature_map_kpca = zz_feature_map(feature_dimension=2, reps=2, entanglement="linear")
qpca_kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map_kpca)
matrix_train = qpca_kernel.evaluate(x_vec=train_f)
matrix_test = qpca_kernel.evaluate(x_vec=test_f, y_vec=train_f)

# 1) Kernel PCA clásico con kernel RBF
kernel_pca_rbf = KernelPCA(n_components=2, kernel="rbf")
train_features_rbf = kernel_pca_rbf.fit_transform(train_f)
test_features_rbf = kernel_pca_rbf.transform(test_f)

# 2) Kernel PCA con kernel cuántico precomputado
kernel_pca_q = KernelPCA(n_components=2, kernel="precomputed")
train_features_q = kernel_pca_q.fit_transform(matrix_train)
test_features_q = kernel_pca_q.transform(matrix_test)

# Entrenar regresión logística lineal sobre la proyección cuántica
logistic_regression = LogisticRegression()
logistic_regression.fit(train_features_q, train_l)

logistic_score = logistic_regression.score(test_features_q, test_l)
print(f"Logistic Regression sobre KPCA cuántico: {logistic_score:.2f}")  # 0.95
```

Al graficar ambas proyecciones lado a lado, se comprueba que el kernel RBF deja las clases mezcladas en el plano principal, mientras que el kernel cuántico las separa casi por completo a lo largo del primer componente principal, permitiendo que una regresión logística alcance un 95% de exactitud en test:

```python
fig, (q_ax, rbf_ax) = plt.subplots(1, 2, figsize=(10, 5))

# Proyección cuántica + frontera lineal de regresión logística
plot_features(q_ax, train_features_q, train_l, 0, "s", "w", "b", "A train")
plot_features(q_ax, train_features_q, train_l, 1, "o", "w", "r", "B train")
plot_features(q_ax, test_features_q, test_l, 0, "s", "b", "w", "A test")
plot_features(q_ax, test_features_q, test_l, 1, "o", "r", "w", "B test")

h = 0.01
x_min, x_max = train_features_q[:, 0].min() - 1, train_features_q[:, 0].max() + 1
y_min, y_max = train_features_q[:, 1].min() - 1, train_features_q[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
predictions = logistic_regression.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
q_ax.contourf(xx, yy, predictions, cmap=plt.cm.RdBu, alpha=0.2)
q_ax.set_xlabel("Componente principal #0")
q_ax.set_ylabel("Componente principal #1")
q_ax.set_title("KPCA con Kernel Cuántico")

# Proyección clásica con RBF
plot_features(rbf_ax, train_features_rbf, train_l, 0, "s", "w", "b", "A train")
plot_features(rbf_ax, train_features_rbf, train_l, 1, "o", "w", "r", "B train")
plot_features(rbf_ax, test_features_rbf, test_l, 0, "s", "b", "w", "A test")
plot_features(rbf_ax, test_features_rbf, test_l, 1, "o", "r", "w", "B test")
rbf_ax.set_xlabel("Componente principal #0")
rbf_ax.set_ylabel("Componente principal #1")
rbf_ax.set_title("KPCA con Kernel RBF clásico")

plt.show()
```

---

## 5. Resumen y algoritmos compatibles

* `FidelityQuantumKernel` estima $K_{ij} = |\langle \phi(\vec{x}_i)|\phi(\vec{x}_j)\rangle|^2$ mediante `ComputeUncompute` y `StatevectorSampler`.
* La matriz resultante puede reutilizarse en cualquier algoritmo de `scikit-learn` que acepte matrices kernel o de afinidad precalculadas, entre ellos:
  * `SVC` y `QSVC` (clasificación).
  * `SpectralClustering` y `AgglomerativeClustering` (clustering).
  * `KernelPCA` (reducción y transformación de características).
  * `SVR` y `QSVR` (regresión por vectores soporte).
  * `KernelRidge` y `GaussianProcessRegressor` (regresión kernel).
* Como extensión directa de este tema, en el [Tema 7](../Tema7/PegasosQSVC.md) se estudia la variante `PegasosQSVC` para escalar a más muestras, y en el [Tema 8](../Tema8/QuantumKernelTraining.md) cómo entrenar los parámetros del propio mapa de características cuántico.

### Referencias

* Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M., & Gambetta, J. M. (2019). *Supervised learning with quantum-enhanced feature spaces*. Nature, 567, 209-212. [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)
* Documentación oficial: [Tutorial 03 - Quantum Kernel Machine Learning](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/03_quantum_kernel.html)
