# Tema 11: Red Neuronal Convolucional Cuántica (QCNN)

[Anterior: Tema 10 - Effective Dimension](../Tema10/EffectiveDimension.md) | [Volver al índice](../README.md) | [Siguiente: Tema 12 - The Quantum Autoencoder](../Tema12/QuantumAutoencoder.md)

En este tema se construye una Red Neuronal Convolucional Cuántica (**QCNN**, *Quantum Convolutional Neural Network*), introducida originalmente por Cong, Choi y Lukin (2019). Se modelan tanto las capas convolucionales como las capas de *pooling* mediante circuitos unitarios parametrizados de dos qubits y se entrena la red para distinguir líneas horizontales y verticales en imágenes pixeladas con ruido de fondo.

> En esta misma carpeta se incluyen además los notebooks [QCNN.ipynb](QCNN.ipynb), [QCNN_bees_ants.ipynb](QCNN_bees_ants.ipynb) y los pesos preentrenados [11_qcnn_initial_point.json](11_qcnn_initial_point.json).

## Índice

1. [Diferencias entre CNN clásica (CCNN) y QCNN](#1-diferencias-entre-cnn-clásica-ccnn-y-qcnn)
   1. [Redes Convolucionales Clásicas (CCNN)](#11-redes-convolucionales-clásicas-ccnn)
   2. [Redes Convolucionales Cuánticas (QCNN)](#12-redes-convolucionales-cuánticas-qcnn)
2. [Componentes de una QCNN](#2-componentes-de-una-qcnn)
   1. [Descomposición unitaria de dos qubits](#21-descomposición-unitaria-de-dos-qubits)
   2. [Capa convolucional cuántica](#22-capa-convolucional-cuántica)
   3. [Capa de pooling cuántica](#23-capa-de-pooling-cuántica)
3. [Generación del dataset de líneas horizontales y verticales](#3-generación-del-dataset-de-líneas-horizontales-y-verticales)
4. [Construcción del modelo QCNN de 8 qubits](#4-construcción-del-modelo-qcnn-de-8-qubits)
5. [Entrenamiento y evaluación](#5-entrenamiento-y-evaluación)
6. [Propiedades destacadas y referencias](#6-propiedades-destacadas-y-referencias)

---

## 1. Diferencias entre CNN clásica (CCNN) y QCNN

### 1.1. Redes Convolucionales Clásicas (CCNN)

Las CNN clásicas procesan datos estructurados (imágenes, audio) alternando dos tipos de capas antes de una cabeza densa (*fully connected*):

* **Capa convolucional:** aplica filtros (*kernels*) locales sobre regiones vecinas para extraer patrones como bordes, líneas o texturas.
* **Capa de *pooling*:** reduce la resolución espacial del mapa de características, disminuyendo el número de parámetros y el coste computacional.

<div align="center">
<img src="images/ccnn_schematic.png" width="80%" alt="Figura 1: Esquema de una CNN clásica">
</div>

*Figura 1. Esquema clásico de una CNN alternando capas convolucionales (C), de pooling (P) y una capa densa final (FC).*

### 1.2. Redes Convolucionales Cuánticas (QCNN)

Una **QCNN** traslada esa arquitectura jerárquica a un circuito cuántico parametrizado:

1. **Codificación:** se carga la imagen pixelada en un estado cuántico mediante un *feature map* (por ejemplo, `z_feature_map` o `zz_feature_map`).
2. **Capa convolucional cuántica:** aplica bloques unitarios parametrizados de 2 qubits sobre pares de qubits vecinos para capturar correlaciones locales.
3. **Capa de *pooling* cuántica:** en un circuito cuántico unitario no se pueden destruir qubits físicamente a mitad de ejecución. Para reducir el número de qubits de $N$ a $N/2$, se aplica un bloque parametrizado de 2 qubits que transfiere información de un qubit origen (*source*) a un qubit destino (*sink*) y, a partir de esa capa, se ignora el qubit origen en el resto del circuito (equivale a tomar su traza parcial). Alternativamente, en hardware con circuitos dinámicos puede realizarse una medición intermedia con retroalimentación clásica condicionada.
4. **Lectura final:** tras $\log_2(N)$ etapas de convolución y *pooling*, queda un único qubit activo cuyo valor esperado $\langle Z \rangle \in [-1, +1]$ determina la clase predicha.

<div align="center">
<img src="images/qcnn_4qubit.png" width="75%" alt="Figura 2: Ejemplo de QCNN de 4 qubits">
</div>

*Figura 2. QCNN de 4 qubits: la primera capa de pooling reduce el sistema de 4 a 2 qubits, y la segunda lo reduce a 1 único qubit de salida.*

---

## 2. Componentes de una QCNN

### 2.1. Descomposición unitaria de dos qubits

Según la descomposición de Cartan (Vatan y Williams, 2004), toda operación unitaria general de 2 qubits en $U(4)$ puede factorizarse con 15 parámetros reales:

$$U = (A_1 \otimes A_2) \cdot N(\alpha, \beta, \gamma) \cdot (A_3 \otimes A_4)$$

donde $A_j \in SU(2)$ son rotaciones locales de 1 qubit y $N(\alpha, \beta, \gamma)$ es el bloque entrelazante canónico:

$$N(\alpha, \beta, \gamma) = \exp\!\Big(i\big[\alpha\, \sigma_x \otimes \sigma_x + \beta\, \sigma_y \otimes \sigma_y + \gamma\, \sigma_z \otimes \sigma_z\big]\Big)$$

Entrenar 15 parámetros por cada par de qubits en cada capa resultaría costoso. Para agilizar la convergencia, restringimos el bloque convolucional únicamente a la parte entrelazante $N(\alpha, \beta, \gamma)$, que se implementa de forma óptima con **3 puertas CNOT y solo 3 parámetros** ($\theta, \phi, \lambda$), relacionados con $\alpha = \frac{\pi}{2} - 2\theta$, $\beta = 2\phi - \frac{\pi}{2}$ y $\gamma = \frac{\pi}{2} - 2\lambda$.

<div align="center">
<img src="images/two_qubit_unitary.png" width="70%" alt="Figura 3: Circuito unitario parametrizado de dos qubits">
</div>

*Figura 3. Implementación óptima con 3 CNOT del bloque entrelazante $N(\alpha, \beta, \gamma)$ (Vatan y Williams, 2004).*

### 2.2. Capa convolucional cuántica

Definimos primero las importaciones, el bloque `conv_circuit` (3 parámetros) y la función `conv_layer`, que acopla primero todos los pares pares $(0, 1), (2, 3), \dots$ y a continuación los pares impares en anillo cerrado $(1, 2), (3, 4), \dots, (N-1, 0)$:

```python
import json
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import z_feature_map
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.model_selection import train_test_split

algorithm_globals.random_seed = 12345
estimator = Estimator()

# Bloque convolucional de 2 qubits con 3 parámetros (Vatan & Williams, 2004)
def conv_circuit(params):
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    target.cx(1, 0)
    target.rz(np.pi / 2, 0)
    return target

# Capa convolucional circular sobre num_qubits (num_qubits * 3 parámetros)
def conv_layer(num_qubits, param_prefix):
    qc = QuantumCircuit(num_qubits, name="Convolutional Layer")
    qubits = list(range(num_qubits))
    param_index = 0
    params = ParameterVector(param_prefix, length=num_qubits * 3)

    # Pares pares: (0,1), (2,3), ...
    for q1, q2 in zip(qubits[0::2], qubits[1::2]):
        qc = qc.compose(conv_circuit(params[param_index : param_index + 3]), [q1, q2])
        qc.barrier()
        param_index += 3

    # Pares impares con condición periódica: (1,2), ..., (N-1, 0)
    for q1, q2 in zip(qubits[1::2], qubits[2::2] + [0]):
        qc = qc.compose(conv_circuit(params[param_index : param_index + 3]), [q1, q2])
        qc.barrier()
        param_index += 3

    qc_inst = qc.to_instruction()
    out = QuantumCircuit(num_qubits)
    out.append(qc_inst, qubits)
    return out
```

### 2.3. Capa de pooling cuántica

En `pool_circuit` eliminamos la última puerta CNOT y la rotación $R_z(\pi/2)$ sobre el qubit `0` porque dicho qubit (*source*) no volverá a utilizarse tras el *pooling* (su rotación final no afecta al estado reducido del qubit `1`, el *sink*). La función `pool_layer` empareja cada qubit de `sources` con su correspondiente en `sinks`, reduciendo los qubits activos a la mitad con $(N / 2) \times 3$ parámetros:

```python
# Bloque de pooling de 2 qubits -> 1 qubit activo (se conserva el qubit 1)
def pool_circuit(params):
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    return target

# Capa de pooling: transfiere información de sources hacia sinks
def pool_layer(sources, sinks, param_prefix):
    num_qubits = len(sources) + len(sinks)
    qc = QuantumCircuit(num_qubits, name="Pooling Layer")
    param_index = 0
    params = ParameterVector(param_prefix, length=(num_qubits // 2) * 3)

    for source, sink in zip(sources, sinks):
        qc = qc.compose(pool_circuit(params[param_index : param_index + 3]), [source, sink])
        qc.barrier()
        param_index += 3

    qc_inst = qc.to_instruction()
    out = QuantumCircuit(num_qubits)
    out.append(qc_inst, range(num_qubits))
    return out
```

---

## 3. Generación del dataset de líneas horizontales y verticales

Trabajamos con imágenes binarias de tamaño $2 \times 4$ (8 píxeles, es decir, 8 qubits):

* **Línea horizontal (etiqueta `-1`):** dos píxeles adyacentes en la misma fila con valor $\frac{\pi}{2}$ (6 posiciones posibles).
* **Línea vertical (etiqueta `+1`):** dos píxeles alineados en la misma columna con valor $\frac{\pi}{2}$ (4 posiciones posibles).
* **Fondo ruidoso:** el resto de píxeles recibe valores aleatorios uniformes en $[0, \frac{\pi}{4}]$.

```python
def generate_dataset(num_images):
    images = []
    labels = []
    hor_array = np.zeros((6, 8))
    ver_array = np.zeros((4, 8))

    # Plantillas de líneas horizontales (pares contiguos dentro de la misma fila)
    j = 0
    for i in range(0, 7):
        if i != 3:  # Evitar saltar del final de la fila 0 al inicio de la fila 1
            hor_array[j][i] = np.pi / 2
            hor_array[j][i + 1] = np.pi / 2
            j += 1

    # Plantillas de líneas verticales (misma columna en fila 0 y fila 1)
    j = 0
    for i in range(0, 4):
        ver_array[j][i] = np.pi / 2
        ver_array[j][i + 4] = np.pi / 2
        j += 1

    for _ in range(num_images):
        rng = algorithm_globals.random.integers(0, 2)
        if rng == 0:
            labels.append(-1)
            idx = algorithm_globals.random.integers(0, 6)
            images.append(np.array(hor_array[idx]))
        else:
            labels.append(1)
            idx = algorithm_globals.random.integers(0, 4)
            images.append(np.array(ver_array[idx]))

        # Añadir ruido aleatorio al fondo
        for i in range(8):
            if images[-1][i] == 0:
                images[-1][i] = algorithm_globals.random.uniform(0, np.pi / 4)

    return images, labels

# Generar 50 imágenes y dividir en 70% train (35) y 30% test (15)
images, labels = generate_dataset(50)
train_images, test_images, train_labels, test_labels = train_test_split(
    images, labels, test_size=0.3, random_state=246
)
```

---

## 4. Construcción del modelo QCNN de 8 qubits

Codificamos los 8 píxeles mediante `z_feature_map(8)` (que obtiene mejor exactitud en este dataset que `zz_feature_map`) y encadenamos tres bloques alternos de convolución y *pooling*:

* **Etapa 1:** `conv_layer(8)` (24 parámetros) $\to$ `pool_layer` de 8 a 4 qubits (12 parámetros), conservando qubits `4, 5, 6, 7`.
* **Etapa 2:** `conv_layer(4)` (12 parámetros) $\to$ `pool_layer` de 4 a 2 qubits (6 parámetros), conservando qubits `6, 7`.
* **Etapa 3:** `conv_layer(2)` (6 parámetros) $\to$ `pool_layer` de 2 a 1 qubit (3 parámetros), conservando únicamente el qubit `7`.

En total el *ansatz* tiene **63 parámetros entrenables**. Como Qiskit ordena los operadores de Pauli en formato *little-endian* (el carácter más a la izquierda actúa sobre el qubit de mayor índice), medir Pauli-$Z$ sobre el último qubit (`q_7`) corresponde al observable `"ZIIIIIII"`.

<div align="center">
<img src="images/qcnn_8qubit.png" width="85%" alt="Figura 4: Arquitectura completa de la QCNN de 8 qubits">
</div>

*Figura 4. Esquema completo de la QCNN de 8 qubits con tres bloques alternos de convolución y pooling hasta el qubit de medida final.*

```python
feature_map = z_feature_map(8)
ansatz = QuantumCircuit(8, name="Ansatz")

# Etapa 1: 8 -> 4 qubits
ansatz.compose(conv_layer(8, "c1"), list(range(8)), inplace=True)
ansatz.compose(pool_layer([0, 1, 2, 3], [4, 5, 6, 7], "p1"), list(range(8)), inplace=True)

# Etapa 2: 4 -> 2 qubits
ansatz.compose(conv_layer(4, "c2"), list(range(4, 8)), inplace=True)
ansatz.compose(pool_layer([0, 1], [2, 3], "p2"), list(range(4, 8)), inplace=True)

# Etapa 3: 2 -> 1 qubit
ansatz.compose(conv_layer(2, "c3"), list(range(6, 8)), inplace=True)
ansatz.compose(pool_layer([0], [1], "p3"), list(range(6, 8)), inplace=True)

# Circuito total = feature_map + ansatz
circuit = QuantumCircuit(8)
circuit.compose(feature_map, range(8), inplace=True)
circuit.compose(ansatz, range(8), inplace=True)

# Observable Z en el qubit 7 (orden little-endian en Qiskit: "ZIIIIIII")
observable = SparsePauliOp.from_list([("Z" + "I" * 7, 1)])

# Descomponer para evitar copias adicionales de instrucciones compuestas
qnn = EstimatorQNN(
    circuit=circuit.decompose(),
    observables=observable,
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters,
    estimator=estimator,
)
```

---

## 5. Entrenamiento y evaluación

Para acelerar la convergencia partimos de los 63 pesos preentrenados guardados en `11_qcnn_initial_point.json` y optimizamos con `COBYLA(maxiter=200)` dentro de `NeuralNetworkClassifier`:

```python
objective_func_vals = []

def callback_graph(weights, obj_func_eval):
    clear_output(wait=True)
    objective_func_vals.append(obj_func_eval)
    plt.title("Función objetivo durante el entrenamiento de la QCNN")
    plt.xlabel("Iteración")
    plt.ylabel("Función objetivo")
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.show()

# Cargar punto inicial preentrenado
with open("11_qcnn_initial_point.json", "r") as f:
    initial_point = json.load(f)

classifier = NeuralNetworkClassifier(
    qnn,
    optimizer=COBYLA(maxiter=200),
    callback=callback_graph,
    initial_point=initial_point,
)

# Entrenamiento
x_train = np.asarray(train_images)
y_train = np.asarray(train_labels)
plt.rcParams["figure.figsize"] = (12, 6)
classifier.fit(x_train, y_train)
print(f"Exactitud en entrenamiento: {100 * classifier.score(x_train, y_train):.2f}%")  # 94.29%

# Evaluación en test
x_test = np.asarray(test_images)
y_test = np.asarray(test_labels)
y_predict = classifier.predict(x_test)
print(f"Exactitud en test: {100 * classifier.score(x_test, y_test):.2f}%")  # 100.00%

# Visualizar predicciones sobre 4 imágenes de test
fig, ax = plt.subplots(2, 2, figsize=(10, 6), subplot_kw={"xticks": [], "yticks": []})
for i in range(4):
    ax[i // 2, i % 2].imshow(test_images[i].reshape(2, 4), aspect="equal")
    etiqueta = "Línea Horizontal (-1)" if y_predict[i] == -1 else "Línea Vertical (+1)"
    ax[i // 2, i % 2].set_title(f"Predicción QCNN: {etiqueta}")
plt.subplots_adjust(wspace=0.1, hspace=0.5)
plt.show()
```

---

## 6. Propiedades destacadas y referencias

* **Ausencia de mesetas estériles (*barren plateaus*):** a diferencia de *ansätze* profundos y genéricos, Pesah et al. (2021) demostraron que las QCNN de profundidad logarítmica $\mathcal{O}(\log N)$ con bloques locales de 2 qubits evitan el desvanecimiento exponencial de gradientes, lo que las convierte en una de las arquitecturas variacionales más entrenables.
* **Parámetros compartidos (invarianza traslacional):** en el artículo original de Cong et al. los filtros dentro de una misma capa comparten parámetros (reduciendo el conteo total a $\mathcal{O}(\log N)$). En la implementación de este tutorial cada bloque tiene parámetros independientes (63 pesos en 8 qubits) para dotar al circuito de mayor flexibilidad con pocos qubits.

### Referencias

* Cong, I., Choi, S., & Lukin, M. D. (2019). *Quantum convolutional neural networks*. Nature Physics, 15, 1273-1278. [doi:10.1038/s41567-019-0648-8](https://doi.org/10.1038/s41567-019-0648-8)
* Vatan, F., & Williams, C. (2004). *Optimal quantum circuits for general two-qubit gates*. Physical Review A, 69(3), 032315.
* Pesah, A., Cerezo, M., Wang, S., Volkoff, T., Sornborger, A. T., & Coles, P. J. (2021). *Absence of Barren Plateaus in Quantum Convolutional Neural Networks*. Physical Review X, 11(4), 041011.
* Documentación oficial: [Tutorial 11 - Quantum Convolutional Neural Networks](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/11_quantum_convolutional_neural_networks.html)
