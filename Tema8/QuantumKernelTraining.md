# Tema 8: Entrenamiento de Kernels Cuánticos (Quantum Kernel Training)

[Anterior: Tema 7 - Pegasos Quantum Support Vector Classifier](../Tema7/PegasosQSVC.md) | [Volver al índice](../README.md) | [Siguiente: Tema 9 - Saving, Loading Models and Continuous Training](../Tema9/SavingLoadingModels.md)

En el [Tema 4](../Tema4/QuantumKernelMachineLearning.md) el mapa de características cuántico era fijo: todos los parámetros del circuito correspondían únicamente a los datos de entrada $\mathbf{x}$. En problemas reales suele desconocerse a priori qué mapa de características alinea mejor el espacio de Hilbert con la estructura del dataset. Este tema introduce el **entrenamiento de kernels cuánticos** mediante **Quantum Kernel Alignment (QKA)** y la clase `QuantumKernelTrainer`, que optimiza parámetros variacionales adicionales dentro del propio mapa de características antes de entrenar la SVM.

## Índice

1. [Quantum Kernel Alignment (QKA) y kernels entrenables](#1-quantum-kernel-alignment-qka-y-kernels-entrenables)
2. [Flujo de trabajo en `qiskit-machine-learning`](#2-flujo-de-trabajo-en-qiskit-machine-learning)
3. [Importaciones y callback para SPSA](#3-importaciones-y-callback-para-spsa)
4. [Preparación del dataset](#4-preparación-del-dataset)
5. [Definición del mapa de características parametrizado](#5-definición-del-mapa-de-características-parametrizado)
6. [Configuración de `TrainableFidelityQuantumKernel` y `QuantumKernelTrainer`](#6-configuración-de-trainablefidelityquantumkernel-y-quantumkerneltrainer)
7. [Entrenamiento del kernel e inspección de resultados](#7-entrenamiento-del-kernel-e-inspección-de-resultados)
8. [Ajuste de `QSVC` con el kernel entrenado y visualización](#8-ajuste-de-qsvc-con-el-kernel-entrenado-y-visualización)

---

## 1. Quantum Kernel Alignment (QKA) y kernels entrenables

Un kernel cuántico parametrizado define el estado cuántico $|\phi_{\boldsymbol{\theta}}(\mathbf{x})\rangle = \mathcal{U}_{\Phi}(\mathbf{x}, \boldsymbol{\theta})|0\rangle^{\otimes n}$, donde $\mathbf{x}$ son las características de entrada y $\boldsymbol{\theta}$ son parámetros variacionales ajustables. La matriz de Gram depende entonces de $\boldsymbol{\theta}$:

$$K_{\boldsymbol{\theta}}(\mathbf{x}_i, \mathbf{x}_j) = \left| \langle \phi_{\boldsymbol{\theta}}(\mathbf{x}_i) | \phi_{\boldsymbol{\theta}}(\mathbf{x}_j) \rangle \right|^2$$

La técnica de **Quantum Kernel Alignment (QKA)** (Glick et al., 2024) adapta iterativamente $\boldsymbol{\theta}$ para maximizar el margen de separación de la SVM sobre el conjunto etiquetado. En `qiskit-machine-learning`, la función de pérdida `SVCLoss` evalúa el objetivo dual de la SVM para cada matriz $K_{\boldsymbol{\theta}}$ candidata y guía al optimizador clásico (como `SPSA`) hacia los parámetros $\boldsymbol{\theta}^*$ que mejor alinean el kernel con las etiquetas del problema.

---

## 2. Flujo de trabajo en `qiskit-machine-learning`

El proceso completo consta de cinco pasos:

1. Preparar el conjunto de datos etiquetado.
2. Construir un circuito `feature_map` que incluya tanto parámetros de entrada como parámetros de entrenamiento (`training_parameters`).
3. Instanciar `TrainableFidelityQuantumKernel` y `QuantumKernelTrainer` con una función de pérdida de kernel (`SVCLoss` / `"svc_loss"`) y un optimizador clásico.
4. Ejecutar `QuantumKernelTrainer.fit(X_train, y_train)` para hallar los parámetros óptimos $\boldsymbol{\theta}^*$.
5. Pasar el kernel ya entrenado (`qka_results.quantum_kernel`) a un modelo de clasificación como `QSVC`.

---

## 3. Importaciones y callback para SPSA

El optimizador `SPSA` invoca la función de callback con cinco argumentos en cada paso (número de evaluaciones, parámetros actuales, valor de la pérdida, tamaño de paso y si el paso fue aceptado). Encapsulamos el registro en la clase `QKTCallback`:

```python
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit.visualization import circuit_drawer
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.datasets import ad_hoc_data
from qiskit_machine_learning.kernels import TrainableFidelityQuantumKernel
from qiskit_machine_learning.kernels.algorithms import QuantumKernelTrainer
from qiskit_machine_learning.optimizers import SPSA
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from sklearn import metrics

class QKTCallback:
    """Almacena la traza de optimización de SPSA durante el entrenamiento del kernel."""

    def __init__(self) -> None:
        self._data = [[] for _ in range(5)]

    def callback(self, x0, x1=None, x2=None, x3=None, x4=None):
        # x0: evaluaciones, x1: parámetros, x2: pérdida, x3: stepsize, x4: aceptado
        self._data[0].append(x0)
        self._data[1].append(x1)
        self._data[2].append(x2)
        self._data[3].append(x3)
        self._data[4].append(x4)

    def get_callback_data(self):
        return self._data

    def clear_callback_data(self):
        self._data = [[] for _ in range(5)]
```

---

## 4. Preparación del dataset

Utilizamos el dataset *ad hoc* en 2 dimensiones con 20 muestras por clase en entrenamiento y 5 por clase en test:

```python
adhoc_dimension = 2
X_train, y_train, X_test, y_test, adhoc_total = ad_hoc_data(
    training_size=20,
    test_size=5,
    n=adhoc_dimension,
    gap=0.3,
    plot_data=False,
    one_hot=False,
    include_sample_total=True,
)
```

---

## 5. Definición del mapa de características parametrizado

Anteponemos a `zz_feature_map(2)` una capa de rotaciones $R_y(\theta_0)$ compartida por ambos qubits. De este modo, el circuito compuesto `fm` contiene dos parámetros de datos (`x[0], x[1]`) y un parámetro entrenable (`θ[0]`):

```python
# Capa de rotación entrenable (mismo ángulo θ[0] en ambos qubits)
training_params = ParameterVector("θ", 1)
fm0 = QuantumCircuit(2)
fm0.ry(training_params[0], 0)
fm0.ry(training_params[0], 1)

# Mapa de características ZZ para codificar los datos de entrada
fm1 = zz_feature_map(2)

# Componer circuito final: primero capa entrenable, luego codificación ZZ
fm = fm0.compose(fm1)

print(circuit_drawer(fm))
print(f"Parámetros entrenables: {training_params}")
```

Esquema del circuito resultante:

```text
     ┌──────────┐┌───┐┌─────────────┐                                          »
q_0: ┤ Ry(θ[0]) ├┤ H ├┤ P(2.0*x[0]) ├──■────────────────────────────────────■──»
     ├──────────┤├───┤├─────────────┤┌─┴─┐┌──────────────────────────────┐┌─┴─┐»
q_1: ┤ Ry(θ[0]) ├┤ H ├┤ P(2.0*x[1]) ├┤ X ├┤ P(2.0*(x[0] - π)*(x[1] - π)) ├┤ X ├»
     └──────────┘└───┘└─────────────┘└───┘└──────────────────────────────┘└───┘»
```

---

## 6. Configuración de `TrainableFidelityQuantumKernel` y `QuantumKernelTrainer`

Para entrenar el kernel necesitamos dos objetos:

1. **`TrainableFidelityQuantumKernel`:** recibe el circuito `fm`, la subrutina `ComputeUncompute` y la lista `training_parameters` para diferenciar qué parámetros se entrenan y cuáles corresponden a las características de entrada.
2. **`QuantumKernelTrainer`:** coordina la optimización usando:
   * `loss="svc_loss"`: instancia `SVCLoss` con sus valores por defecto (si se requieren hiperparámetros personalizados como `C` o `max_iter`, se instancia `SVCLoss(...)` explícitamente).
   * `optimizer`: aquí `SPSA` con 10 iteraciones, `learning_rate=0.05` y `perturbation=0.05`.
   * `initial_point`: punto inicial cuya longitud debe coincidir con el número de parámetros en `training_parameters` (en este caso `[np.pi / 2]`).

```python
sampler = Sampler()
fidelity = ComputeUncompute(sampler=sampler)

# Kernel cuántico con parámetros entrenables
quant_kernel = TrainableFidelityQuantumKernel(
    fidelity=fidelity,
    feature_map=fm,
    training_parameters=training_params,
)

# Optimizador SPSA con callback
cb_qkt = QKTCallback()
spsa_opt = SPSA(
    maxiter=10,
    callback=cb_qkt.callback,
    learning_rate=0.05,
    perturbation=0.05,
)

# Entrenador de kernel cuántico (QKA mediante SVCLoss)
qkt = QuantumKernelTrainer(
    quantum_kernel=quant_kernel,
    loss="svc_loss",
    optimizer=spsa_opt,
    initial_point=[np.pi / 2],
)
```

---

## 7. Entrenamiento del kernel e inspección de resultados

Al llamar a `qkt.fit(X_train, y_train)`, el entrenador devuelve un objeto `QuantumKernelTrainerResult` con los siguientes campos:

| Campo | Descripción |
| --- | --- |
| `optimal_parameters` | Diccionario `{Parameter: valor_óptimo}` |
| `optimal_point` | Vector NumPy con los parámetros óptimos encontrados |
| `optimal_value` | Valor mínimo alcanzado por la función de pérdida (`SVCLoss`) |
| `optimizer_evals` | Número total de evaluaciones de la pérdida realizadas por el optimizador |
| `optimizer_time` | Tiempo invertido en la optimización |
| `quantum_kernel` | Instancia de `TrainableFidelityQuantumKernel` con los parámetros óptimos ya asignados |

```python
# Entrenar los parámetros del kernel
qka_results = qkt.fit(X_train, y_train)
optimized_kernel = qka_results.quantum_kernel
print(qka_results)
```

Salida típica:

```text
optimal_parameters: {ParameterVectorElement(θ[0]): 1.6621}
optimal_point:      array([1.66210049])
optimal_value:      17.2609
optimizer_evals:    30
```

---

## 8. Ajuste de `QSVC` con el kernel entrenado y visualización

Una vez fijados los parámetros óptimos en `optimized_kernel`, lo entregamos a `QSVC` exactamente igual que un kernel fijo, evaluamos con `balanced_accuracy_score` y graficamos tanto la curva de convergencia de `SVCLoss` como la matriz de Gram final:

```python
# Clasificación con QSVC usando el kernel ya optimizado
qsvc = QSVC(quantum_kernel=optimized_kernel)
qsvc.fit(X_train, y_train)

labels_test = qsvc.predict(X_test)
accuracy_test = metrics.balanced_accuracy_score(y_true=y_test, y_pred=labels_test)
print(f"Balanced accuracy en test: {accuracy_test}")  # 1.0

# Visualizar evolución de la pérdida y matriz kernel resultante
plot_data = cb_qkt.get_callback_data()
K = optimized_kernel.evaluate(X_train)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(range(1, len(plot_data[0]) + 1), np.array(plot_data[2]), c="k", marker="o")
ax[0].set_xlabel("Iteraciones")
ax[0].set_ylabel("SVCLoss")
ax[0].set_title("Convergencia del Quantum Kernel Alignment")

ax[1].imshow(K, cmap=matplotlib.colormaps["bwr"])
ax[1].set_title("Matriz kernel entrenada (K_train)")
fig.tight_layout()
plt.show()
```

### Referencias

* Glick, J. R., Gujarati, T. P., Córcoles, A. D., Kim, Y., Kandala, A., Gambetta, J. M., & Temme, K. (2024). *Covariant quantum kernels for data with group structure*. Nature Physics, 20, 479-483. [arXiv:2105.03406](https://arxiv.org/abs/2105.03406)
* Documentación oficial: [Tutorial 08 - Quantum Kernel Training for Machine Learning Applications](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/08_quantum_kernel_trainer.html)
