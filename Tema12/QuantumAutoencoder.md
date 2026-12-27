# Tema 12: El Autoencoder Cuántico (Quantum Autoencoder)

[Anterior: Tema 11 - Quantum Convolutional Neural Network (QCNN)](../Tema11/QCNN.md) | [Volver al índice](../README.md) | [Siguiente: Tema 13 - Quantum Bayesian Inference](../Tema13/QuantumBayesianInference.md)

Un **Autoencoder Cuántico (QAE)** es un circuito cuántico parametrizado diseñado para comprimir un estado cuántico de $n + k$ qubits en un espacio latente más pequeño de $n$ qubits conservando la información esencial para reconstruirlo después. Basado en el trabajo de Romero, Olson y Aspuru-Guzik (2017), este tema desarrolla su arquitectura, la reducción de la función de coste mediante el **SWAP Test** y dos aplicaciones prácticas: compresión del estado *Domain Wall* y compresión/eliminación de ruido en imágenes de dígitos `0` y `1`.

> En esta carpeta también se incluye el archivo de pesos preentrenados [12_qae_initial_point.json](12_qae_initial_point.json).

## Índice

1. [Del Autoencoder Clásico (CAE) al Autoencoder Cuántico (QAE)](#1-del-autoencoder-clásico-cae-al-autoencoder-cuántico-qae)
2. [Componentes y registros del circuito QAE](#2-componentes-y-registros-del-circuito-qae)
3. [Función de pérdida y SWAP Test](#3-función-de-pérdida-y-swap-test)
4. [Construcción del circuito autoencoder](#4-construcción-del-circuito-autoencoder)
5. [Ejemplo 1: Compresión del estado Domain Wall](#5-ejemplo-1-compresión-del-estado-domain-wall)
6. [Ejemplo 2: Compresión de imágenes ruidosas de dígitos](#6-ejemplo-2-compresión-de-imágenes-ruidosas-de-dígitos)
7. [Aplicaciones y referencias](#7-aplicaciones-y-referencias)

---

## 1. Del Autoencoder Clásico (CAE) al Autoencoder Cuántico (QAE)

Un **autoencoder clásico (CAE)** aprende una representación comprimida de los datos mediante tres etapas: capa de entrada (dimensión $n$), capa cuello de botella o espacio latente (dimensión menor) y capa de salida que reconstruye la entrada original a través de un decodificador.

<div align="center">
<img src="images/qae_fig1_wide.png" width="75%" alt="Figura 1: Autoencoder clásico">
</div>

*Figura 1. Esquema de un autoencoder clásico: entrada (1), cuello de botella (2) y salida reconstruida (3).*

Un **Autoencoder Cuántico (QAE)** aplica exactamente la misma idea a estados cuánticos:

1. **Entrada:** estado cuántico $|\psi_{AB}\rangle$ sobre $n + k$ qubits, dividido en un subespacio **latente $A$** ($n$ qubits) y un subespacio **basura o *trash* $B$** ($k$ qubits).
2. **Codificador (*Encoder*):** circuito unitario parametrizado $U(\boldsymbol{\theta})$ entrenado para desacoplar ambos registros y llevar el estado de entrada a la forma factorizada $|\psi_{\text{comp}}\rangle_A \otimes |0\rangle^{\otimes k}_B$. Al descartar los $k$ qubits de basura $B$, la información queda comprimida en los $n$ qubits latentes.
3. **Decodificador (*Decoder*):** se añaden $k$ qubits frescos en el estado de referencia $|a\rangle_{B'} = |0\rangle^{\otimes k}$ y se aplica el adjunto $U^\dagger(\boldsymbol{\theta})$ sobre $A \cup B'$ para reconstruir el estado original $|\psi_{AB}\rangle$.

<div align="center">
<img src="images/qae_fig2_wide.png" width="75%" alt="Figura 2: Autoencoder cuántico">
</div>

*Figura 2. Esquema conceptual de un Autoencoder Cuántico con codificador $U(\boldsymbol{\theta})$, cuello de botella latente y decodificador $U^\dagger(\boldsymbol{\theta})$.*

---

## 2. Componentes y registros del circuito QAE

En Qiskit todos los qubits deben declararse al inicio del circuito. Por ello, durante la fase de entrenamiento incluimos simultáneamente cuatro registros:

* **Espacio latente $A$:** $n$ qubits (`num_latent`).
* **Espacio *trash* $B$:** $k$ qubits (`num_trash`).
* **Espacio de referencia $B'$:** $k$ qubits inicializados en $|0\rangle^{\otimes k}$.
* **Qubit auxiliar + 1 bit clásico:** empleados para ejecutar el *SWAP Test* entre $B$ y $B'$.

En total el circuito de entrenamiento utiliza $n + 2k + 1$ qubits. Para $n = 3$ y $k = 2$, esto supone $3 + 4 + 1 = 8$ qubits y 1 bit clásico.

<div align="center">
<img src="images/qae_fig3_wide.png" width="75%" alt="Figura 3: Registros de entrada del QAE">
</div>

*Figura 3. Distribución de los registros de entrada, referencia, qubit auxiliar y registro clásico en un QAE.*

---

## 3. Función de pérdida y SWAP Test

El objetivo teórico consiste en maximizar la fidelidad entre el estado de entrada $|\psi_{AB}\rangle$ y el estado reconstruido $\rho_{\text{out}}$:

$$\max_{\boldsymbol{\theta}} \, F(\psi_{AB},\, \rho_{\text{out}}), \qquad \rho_{\text{out}} = U^\dagger(\boldsymbol{\theta})_{AB'}\, \operatorname{Tr}_B\!\Big[U(\boldsymbol{\theta})_{AB}\big(\psi_{AB} \otimes a_{B'}\big)U^\dagger(\boldsymbol{\theta})_{AB}\Big] U(\boldsymbol{\theta})_{AB'}$$

Evaluar directamente esa fidelidad sobre los $n + k$ qubits exige circuitos profundos. Romero et al. (2017) demostraron que, fijando el estado de referencia $|a\rangle_{B'} = |0\rangle^{\otimes k}$, maximizar la fidelidad de reconstrucción completa es matemáticamente equivalente a maximizar la fidelidad entre el estado reducido del espacio *trash* $B$ y el estado de referencia $B'$:

$$\max_{\boldsymbol{\theta}} \, F\!\Big(\operatorname{Tr}_A\!\big[U(\boldsymbol{\theta})_{AB}\,\psi_{AB}\,U^\dagger(\boldsymbol{\theta})_{AB}\big],\, a_{B'}\Big)$$

Esta formulación presenta dos ventajas inmediatas: durante el entrenamiento **no hace falta ejecutar el decodificador $U^\dagger(\boldsymbol{\theta})$**, y solo comparamos registros de $k$ qubits en lugar de $n + k$.

### El SWAP Test

Para medir la fidelidad entre los $k$ qubits de $B$ y los $k$ qubits de $B'$ aplicamos el **SWAP Test** con un qubit auxiliar $|0\rangle_{\text{aux}}$:

1. Aplicar $H$ al qubit auxiliar.
2. Aplicar puertas Fredkin (`cswap`) controladas por el qubit auxiliar entre cada par de qubits $(B_i, B'_i)$ para $i = 0, \dots, k-1$.
3. Aplicar nuevamente $H$ al qubit auxiliar y medirlo.

La probabilidad de medir $|1\rangle$ en el qubit auxiliar es:

$$P(\text{aux} = 1) = \frac{1 - F(\rho_B, |a\rangle_{B'})}{2}$$

De modo que si los dos estados son idénticos ($F = 1$), la probabilidad de medir $|1\rangle$ es exactamente $0$. En $M$ ejecuciones con $L$ conteos del resultado $|1\rangle$, el estimador de fidelidad es $S = 1 - \frac{2L}{M}$. Por tanto, basta **minimizar $P(\text{aux} = 1)$** como función de coste.

---

## 4. Construcción del circuito autoencoder

Usamos `real_amplitudes` con `reps=5` como codificador por ser un circuito 2-local de amplitudes reales compatible con conectividad restringida.

<div align="center">
<img src="images/qae_fig4_wide.png" width="80%" alt="Figura 4: Circuito de entrenamiento del QAE con SWAP Test">
</div>

*Figura 4. Circuito de entrenamiento del QAE con $n=3$ qubits latentes, $k=2$ qubits trash, 2 qubits de referencia y 1 qubit auxiliar para el SWAP Test.*

```python
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_machine_learning.circuit.library import raw_feature_vector
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals

algorithm_globals.random_seed = 42
sampler = Sampler()

def ansatz(num_qubits):
    return real_amplitudes(num_qubits, reps=5)

def auto_encoder_circuit(num_latent, num_trash):
    qr = QuantumRegister(num_latent + 2 * num_trash + 1, "q")
    cr = ClassicalRegister(1, "c")
    circuit = QuantumCircuit(qr, cr)

    # Codificador sobre los qubits [0 .. num_latent + num_trash - 1]
    circuit.compose(
        ansatz(num_latent + num_trash),
        range(0, num_latent + num_trash),
        inplace=True,
    )
    circuit.barrier()

    # SWAP Test entre espacio trash y espacio de referencia
    auxiliary_qubit = num_latent + 2 * num_trash
    circuit.h(auxiliary_qubit)
    for i in range(num_trash):
        circuit.cswap(auxiliary_qubit, num_latent + i, num_latent + num_trash + i)
    circuit.h(auxiliary_qubit)
    circuit.measure(auxiliary_qubit, cr[0])
    return circuit

num_latent = 3
num_trash = 2
ae = auto_encoder_circuit(num_latent, num_trash)
ae.draw(output="mpl", style="clifford")
```

---

## 5. Ejemplo 1: Compresión del estado Domain Wall

Preparamos el estado *Domain Wall* de 5 qubits $|00111\rangle$ (en ordenación de circuito, puertas `X` en los qubits 2, 3 y 4) y entrenamos el codificador para comprimirlo en los 3 qubits latentes dejando los qubits *trash* (`3` y `4`) en $|00\rangle$:

```python
def domain_wall(circuit, a, b):
    for i in np.arange(int(b / 2), int(b)):
        circuit.x(i)
    return circuit

domain_wall_circuit = domain_wall(QuantumCircuit(5), 0, 5)

# Unir preparación del estado de entrada + circuito QAE con SWAP Test
qc = QuantumCircuit(num_latent + 2 * num_trash + 1, 1)
qc = qc.compose(domain_wall_circuit, range(num_latent + num_trash))
qc = qc.compose(ae)

# SamplerQNN devuelve [P(aux=0), P(aux=1)] usando función identidad
def identity_interpret(x):
    return x

qnn = SamplerQNN(
    circuit=qc,
    input_params=[],
    weight_params=ae.parameters,
    interpret=identity_interpret,
    output_shape=2,
    sampler=sampler,
)

# Función de coste: probabilidad de medir |1> en el qubit auxiliar
objective_func_vals = []

def cost_func_domain(params_values):
    probabilities = qnn.forward([], params_values)
    cost = np.sum(probabilities[:, 1])

    clear_output(wait=True)
    objective_func_vals.append(cost)
    plt.title("Pérdida SWAP Test (Domain Wall)")
    plt.xlabel("Iteración")
    plt.ylabel("P(aux = 1)")
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.show()
    return cost

# Optimización con COBYLA (150 iteraciones, ~30 s)
opt = COBYLA(maxiter=150)
initial_point = algorithm_globals.random.random(ae.num_parameters)
opt_result = opt.minimize(cost_func_domain, initial_point)
```

### Validación de reconstrucción (Codificador + Reset + Decodificador)

Para comprobar que la compresión funciona de verdad, aplicamos el codificador entrenado, **reseteamos** a $|0\rangle$ los dos qubits de basura (`q_3` y `q_4`) borrando toda información residual en ellos, aplicamos el decodificador $U^\dagger(\boldsymbol{\theta}^*)$ y comparamos el vector de estado final con el original:

```python
test_qc = QuantumCircuit(num_latent + num_trash)
test_qc = test_qc.compose(domain_wall_circuit)
ansatz_qc = ansatz(num_latent + num_trash)
test_qc = test_qc.compose(ansatz_qc)
test_qc.barrier()
# Borrar los qubits trash (simula descartarlos y sustituirlos por |00>)
test_qc.reset(4)
test_qc.reset(3)
test_qc.barrier()
# Decodificador = inverso del codificador
test_qc = test_qc.compose(ansatz_qc.inverse())
test_qc = test_qc.assign_parameters(opt_result.x)

sv_in = Statevector(domain_wall_circuit)
sv_out = Statevector(test_qc)

# Solapamiento |<in|out>| (usado en el tutorial: ~0.92) y fidelidad cuántica |<in|out>|^2
overlap = np.abs(np.vdot(sv_in.data, sv_out.data))
fid = state_fidelity(sv_in, sv_out)
print(f"Solapamiento |<in|out>|: {overlap:.4f} | Fidelidad cuántica |<in|out>|^2: {fid:.4f}")
```

---

## 6. Ejemplo 2: Compresión de imágenes ruidosas de dígitos

Aplicamos el mismo autoencoder de 5 a 3 qubits para comprimir imágenes ruidosas de tamaño $8 \times 4$ (32 píxeles) que representan los dígitos `0` y `1`.

Como $2^5 = 32$, cada imagen normalizada ($\|\mathbf{x}\|_2 = 1$) puede cargarse en las amplitudes de solo 5 qubits mediante **codificación de amplitud** (*Amplitude Encoding*) usando `raw_feature_vector(32)`:

```python
def zero_idx(j, i):
    return [
        [i, j], [i - 1, j - 1], [i - 1, j + 1], [i - 2, j - 1], [i - 2, j + 1],
        [i - 3, j - 1], [i - 3, j + 1], [i - 4, j - 1], [i - 4, j + 1], [i - 5, j],
    ]

def one_idx(i, j):
    return [[i, j - 1], [i, j - 2], [i, j - 3], [i, j - 4], [i, j - 5], [i - 1, j - 4], [i, j]]

def get_dataset_digits(num, draw=False):
    train_images, train_labels = [], []
    for _ in range(num // 2):
        img = algorithm_globals.random.uniform(0, 0.1, size=(8, 4))
        for i, j in one_idx(2, 6):
            img[j][i] = algorithm_globals.random.uniform(0.9, 1.0)
        train_images.append(img)
        train_labels.append(1)

    for _ in range(num // 2):
        img = algorithm_globals.random.uniform(0, 0.1, size=(8, 4))
        for k, j in zero_idx(2, 6):
            img[k][j] = algorithm_globals.random.uniform(0.9, 1.0)
        train_images.append(img)
        train_labels.append(0)

    train_images = np.array(train_images).reshape(num, 32)
    # Normalizar cada vector a norma L2 = 1 para Amplitude Encoding
    norms = np.linalg.norm(train_images, axis=1, keepdims=True)
    train_images = train_images / norms
    return train_images, train_labels

train_images, _ = get_dataset_digits(2)
```

Ahora conectamos `raw_feature_vector(32)` delante del circuito `auto_encoder_circuit(3, 2)`, promediamos la probabilidad de error del SWAP Test sobre todas las imágenes de entrenamiento y arrancamos desde los pesos preentrenados en `12_qae_initial_point.json`:

```python
fm = raw_feature_vector(2 ** (num_latent + num_trash))  # 32 amplitudes -> 5 qubits
ae = auto_encoder_circuit(num_latent, num_trash)

qc_digits = QuantumCircuit(num_latent + 2 * num_trash + 1, 1)
qc_digits = qc_digits.compose(fm, range(num_latent + num_trash))
qc_digits = qc_digits.compose(ae)

qnn_digits = SamplerQNN(
    circuit=qc_digits,
    input_params=fm.parameters,
    weight_params=ae.parameters,
    interpret=identity_interpret,
    output_shape=2,
    sampler=sampler,
)

objective_func_vals = []

def cost_func_digits(params_values):
    probabilities = qnn_digits.forward(train_images, params_values)
    cost = np.sum(probabilities[:, 1]) / train_images.shape[0]
    objective_func_vals.append(cost)
    return cost

with open("12_qae_initial_point.json", "r") as f:
    initial_point = json.load(f)

opt = COBYLA(maxiter=150)
opt_result = opt.minimize(fun=cost_func_digits, x0=initial_point)

# Reconstruir imágenes nuevas (test) tras comprimir a 3 qubits y resetear los 2 qubits trash
test_qc = QuantumCircuit(num_latent + num_trash)
test_qc = test_qc.compose(fm)
ansatz_qc = ansatz(num_latent + num_trash)
test_qc = test_qc.compose(ansatz_qc)
test_qc.barrier()
test_qc.reset(4)
test_qc.reset(3)
test_qc.barrier()
test_qc = test_qc.compose(ansatz_qc.inverse())

test_images, test_labels = get_dataset_digits(2, draw=False)
for image, label in zip(test_images, test_labels):
    original_sv = np.abs(Statevector(fm.assign_parameters(image)).data) ** 2
    output_sv = np.abs(
        Statevector(test_qc.assign_parameters(np.concatenate((image, opt_result.x)))).data
    ) ** 2

    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.imshow(original_sv.reshape(8, 4))
    ax1.set_title(f"Entrada (dígito {label})")
    ax2.imshow(output_sv.reshape(8, 4))
    ax2.set_title("Reconstrucción tras compresión 5->3 qubits")
    plt.show()
```

Al pasar por el cuello de botella de 3 qubits, el autoencoder no solo reconstruye la forma reconocible del `0` y el `1`, sino que además atenúa el ruido de fondo aleatorio.

---

## 7. Aplicaciones y referencias

* **Compresión de datos cuánticos:** reducir el número de qubits necesarios para almacenar o transmitir estados cuánticos a través de canales con ruido.
* **Eliminación de ruido (*Quantum Denoising*):** filtrar fluctuaciones no estructuradas conservando el subespacio de señal en los qubits latentes.
* **Química cuántica y materia condensada:** compresión de estados fundamentales parametrizados (como el modelo de Hubbard o cadenas de espín) para simulaciones con menos qubits.

### Referencias

* Romero, J., Olson, J. P., & Aspuru-Guzik, A. (2017). *Quantum autoencoders for efficient compression of quantum data*. Quantum Science and Technology, 2(4), 045001. [arXiv:1612.02806](https://arxiv.org/abs/1612.02806)
* Documentación oficial: [Tutorial 12 - The Quantum Autoencoder](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/12_quantum_autoencoder.html)
