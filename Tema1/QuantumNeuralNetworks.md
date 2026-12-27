# Tema 1: Redes Neuronales Cuánticas (QNN)

[Volver al índice](../README.md) | [Siguiente: Tema 2 - Neural Network Classifier & Regressor](../Tema2/NeuralNetworkClassifierRegressor.md)

Este tema recoge los fundamentos y el uso de las distintas implementaciones de redes neuronales cuánticas (QNN) disponibles en `qiskit-machine-learning`, actualizadas a la API de Qiskit 2.x y Primitives V2 (`StatevectorEstimator` y `StatevectorSampler`).

## Índice

1. [Introducción a las Redes Neuronales Cuánticas (QNN)](#1-introducción-a-las-redes-neuronales-cuánticas-qnn)
   1. [Redes Neuronales Cuánticas vs Redes Neuronales Clásicas](#11-redes-neuronales-cuánticas-vs-redes-neuronales-clásicas)
   2. [Implementación en `qiskit-machine-learning`](#12-implementación-en-qiskit-machine-learning)
2. [Cómo instanciar QNNs](#2-cómo-instanciar-qnns)
   1. [`EstimatorQNN`](#21-estimatorqnn)
   2. [`SamplerQNN`](#22-samplerqnn)
3. [Cómo ejecutar el Forward Pass](#3-cómo-ejecutar-el-forward-pass)
   1. [Configuración de entradas y pesos aleatorios](#31-configuración-de-entradas-y-pesos-aleatorios)
   2. [Forward Pass sin lotes](#32-forward-pass-sin-lotes)
   3. [Forward Pass con lotes (batched)](#33-forward-pass-con-lotes-batched)
4. [Cómo ejecutar el Backward Pass](#4-cómo-ejecutar-el-backward-pass)
   1. [Backward Pass sin gradientes de entrada](#41-backward-pass-sin-gradientes-de-entrada)
   2. [Backward Pass con gradientes de entrada](#42-backward-pass-con-gradientes-de-entrada)
5. [Funcionalidades avanzadas](#5-funcionalidades-avanzadas)
   1. [`EstimatorQNN` con múltiples observables](#51-estimatorqnn-con-múltiples-observables)
   2. [`SamplerQNN` con función `interpret` personalizada](#52-samplerqnn-con-función-interpret-personalizada)
6. [Tabla comparativa y puntos clave](#6-tabla-comparativa-y-puntos-clave)

---

## 1. Introducción a las Redes Neuronales Cuánticas (QNN)

### 1.1. Redes Neuronales Cuánticas vs Redes Neuronales Clásicas

Las redes neuronales clásicas son modelos algorítmicos inspirados en el cerebro humano, entrenables para reconocer patrones y resolver problemas complejos. Se componen de nodos interconectados (neuronas) organizados en capas, cuyos pesos se ajustan mediante estrategias de aprendizaje automático o aprendizaje profundo.

El *Quantum Machine Learning* (QML) combina conceptos de computación cuántica y aprendizaje automático clásico para diseñar nuevos esquemas de aprendizaje. Las redes neuronales cuánticas (QNN) aplican este principio al unir redes neuronales clásicas con circuitos cuánticos parametrizados (PQC).

Las QNN pueden observarse desde dos perspectivas complementarias:

1. **Perspectiva de Machine Learning:** son modelos entrenables para detectar patrones en los datos, análogos a las redes clásicas. Cargan datos clásicos (entradas) en un estado cuántico y los procesan mediante puertas cuánticas parametrizadas por pesos ajustables. El resultado de la medición alimenta una función de pérdida para optimizar los pesos mediante retropropagación u optimizadores clásicos.
2. **Perspectiva de Computación Cuántica:** son algoritmos variacionales basados en circuitos cuánticos parametrizados. Dichos circuitos constan de un mapa de características (*feature map*, con los parámetros de entrada) y un *ansatz* (con los pesos entrenables).

<div align="center">
<img src="images/img1.png" width="50%" height="50%" alt="Figura 1: Estructura genérica de una red neuronal cuántica">
</div>

*Figura 1. Estructura genérica de una red neuronal cuántica (QNN).*

Ambas visiones se complementan y no exigen definiciones rígidas de conceptos clásicos como "neurona cuántica" o "capa" dentro de una QNN.

### 1.2. Implementación en `qiskit-machine-learning`

En `qiskit-machine-learning`, las QNN actúan como unidades computacionales agnósticas a la aplicación. El módulo define una interfaz abstracta y dos implementaciones concretas:

* **[NeuralNetwork](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.neural_networks.NeuralNetwork.html):** clase base abstracta de la que heredan todas las QNN. Expone los métodos `forward` y `backward`, que reciben muestras de datos y pesos entrenables.
* **[EstimatorQNN](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.neural_networks.EstimatorQNN.html):** evalúa valores esperados de uno o varios observables mecánico-cuánticos, $\langle \psi(\mathbf{x}, \boldsymbol{\theta}) | \hat{O} | \psi(\mathbf{x}, \boldsymbol{\theta}) \rangle$.
* **[SamplerQNN](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.neural_networks.SamplerQNN.html):** consume directamente las distribuciones de probabilidad obtenidas al muestrear las cadenas de bits del circuito cuántico.

Ambas implementaciones se apoyan en las [primitivas de Qiskit](https://quantum.cloud.ibm.com/docs/api/qiskit/primitives) (`BaseEstimatorV2` y `BaseSamplerV2`), que permiten ejecutar las QNN tanto en simuladores locales (`StatevectorEstimator`, `StatevectorSampler`) como en hardware cuántico real a través de Qiskit Runtime. Si no se pasa una primitiva al constructor, la red instancia automáticamente la primitiva de referencia basada en vector de estados.

Las instancias de `NeuralNetwork` no mantienen estado interno (*stateless*): no almacenan los pesos entrenados ni implementan por sí solas el bucle de entrenamiento. Esa responsabilidad recae en los algoritmos de nivel superior (clasificadores, regresores o conectores con PyTorch).

Antes de instanciar redes conviene fijar la semilla global para asegurar reproducibilidad:

```python
from qiskit_machine_learning.utils import algorithm_globals

# Fijar la semilla aleatoria global para reproducir resultados entre ejecuciones
algorithm_globals.random_seed = 42
```

> **Nota de migración:** en versiones anteriores (`qiskit-machine-learning < 0.8`), `algorithm_globals` se importaba desde `qiskit_algorithms.utils` o `qiskit.utils`. Desde la serie 0.8/0.9 se importa directamente desde `qiskit_machine_learning.utils`.

---

## 2. Cómo instanciar QNNs

### 2.1. `EstimatorQNN`

`EstimatorQNN` recibe un circuito cuántico parametrizado y un observable (o lista de observables) para calcular valores esperados en el *forward pass*. Si no se especifica ningún observable, se construye por defecto el producto tensorial $Z^{\otimes n}$, donde $n$ es el número de qubits del circuito.

**Construcción del circuito parametrizado:**

```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

# Definir dos parámetros: input1 para la entrada de datos y weight1 como peso entrenable
params1 = [Parameter("input1"), Parameter("weight1")]

# Crear un circuito cuántico de 1 qubit
qc1 = QuantumCircuit(1)
# Puerta Hadamard en el qubit 0 para crear superposición
qc1.h(0)
# Rotación en el eje Y parametrizada por la entrada input1
qc1.ry(params1[0], 0)
# Rotación en el eje X parametrizada por el peso weight1
qc1.rx(params1[1], 0)

# Dibujar el circuito
qc1.draw("mpl", style="clifford")
```

**Definición de un observable personalizado ($Y^{\otimes n}$):**

```python
from qiskit.quantum_info import SparsePauliOp

# Observable Pauli-Y aplicado sobre todos los qubits con coeficiente 1
observable1 = SparsePauliOp.from_list([("Y" * qc1.num_qubits, 1)])
```

**Creación de `EstimatorQNN`:**

Los argumentos principales del constructor son:

* `circuit`: circuito cuántico parametrizado.
* `observables`: observable único o lista de observables (`SparsePauliOp`).
* `input_params`: lista de parámetros del circuito tratados como entradas de la red.
* `weight_params`: lista de parámetros tratados como pesos ajustables.
* `estimator`: instancia opcional de la primitiva `Estimator` (por ejemplo, `StatevectorEstimator` en simulación local o `EstimatorV2` de `qiskit_ibm_runtime` en hardware real).
* `pass_manager`: gestor de pasadas de transpilación opcional, obligatorio cuando se usa una primitiva que requiere circuitos adaptados a la topología del backend (en ese caso también debe ajustarse el *layout* del observable).

```python
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit_machine_learning.neural_networks import EstimatorQNN

# Instanciar la primitiva local basada en vector de estados
estimator = Estimator()

# Crear la red neuronal cuántica estimadora
estimator_qnn = EstimatorQNN(
    circuit=qc1,
    observables=observable1,
    input_params=[params1[0]],
    weight_params=[params1[1]],
    estimator=estimator,
)
```

### 2.2. `SamplerQNN`

`SamplerQNN` se instancia de forma análoga a `EstimatorQNN`, pero no requiere observables porque trabaja directamente con las probabilidades de medir cada cadena de bits del circuito.

Por defecto, cada cadena de bits se convierte en su índice entero en $\{0, 1, \dots, 2^n - 1\}$ y la salida es un vector de probabilidades de longitud $2^n$. Como esta dimensión crece exponencialmente con el número de qubits $n$, `SamplerQNN` admite una función opcional `interpret` que proyecta cada entero medido a un nuevo entero no negativo (por ejemplo, su paridad binaria, reduciendo la salida a longitud 2 independientemente de $n$).

* Si se proporciona `interpret`, la red no puede inferir el tamaño de salida y resulta obligatorio pasar también `output_shape`.
* Además de `sampler`, `pass_manager`, `input_params` y `weight_params`, el constructor acepta `input_gradients`, `interpret` y `output_shape`.

**Ejemplo de circuito de 2 qubits con `ParameterVector`:**

```python
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

# Vectores de parámetros: 2 entradas y 4 pesos entrenables
inputs2 = ParameterVector("input", 2)
weights2 = ParameterVector("weight", 4)
print(f"Parámetros de entrada: {[str(item) for item in inputs2.params]}")
print(f"Parámetros de peso: {[str(item) for item in weights2.params]}")

# Construir un circuito de 2 qubits con rotaciones Ry y entrelazamiento CNOT
qc2 = QuantumCircuit(2)

# Codificación de las entradas
qc2.ry(inputs2[0], 0)
qc2.ry(inputs2[1], 1)

# Primera puerta CNOT para entrelazar ambos qubits
qc2.cx(0, 1)

# Primera capa de pesos entrenables
qc2.ry(weights2[0], 0)
qc2.ry(weights2[1], 1)

# Segunda puerta CNOT
qc2.cx(0, 1)

# Segunda capa de pesos entrenables
qc2.ry(weights2[2], 0)
qc2.ry(weights2[3], 1)

qc2.draw("mpl", style="clifford")
```

**Creación de `SamplerQNN`:**

```python
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.neural_networks import SamplerQNN

# Instanciar la primitiva Sampler local
sampler = Sampler()

# Crear la red neuronal cuántica basada en muestreo
sampler_qnn = SamplerQNN(
    circuit=qc2,
    input_params=inputs2,
    weight_params=weights2,
    sampler=sampler,
)
```

---

## 3. Cómo ejecutar el Forward Pass

### 3.1. Configuración de entradas y pesos aleatorios

En un escenario real, las entradas provienen del conjunto de datos y los pesos los fija el optimizador o un modelo preentrenado. Para ilustrar el flujo de ejecución generamos vectores aleatorios con las dimensiones exactas de cada red (`num_inputs` y `num_weights`):

```python
# Entradas y pesos aleatorios para EstimatorQNN (1 entrada, 1 peso)
estimator_qnn_input = algorithm_globals.random.random(estimator_qnn.num_inputs)
estimator_qnn_weights = algorithm_globals.random.random(estimator_qnn.num_weights)

print(
    f"Entradas EstimatorQNN ({estimator_qnn.num_inputs}): {estimator_qnn_input}\n"
    f"Pesos EstimatorQNN ({estimator_qnn.num_weights}): {estimator_qnn_weights}"
)

# Entradas y pesos aleatorios para SamplerQNN (2 entradas, 4 pesos)
sampler_qnn_input = algorithm_globals.random.random(sampler_qnn.num_inputs)
sampler_qnn_weights = algorithm_globals.random.random(sampler_qnn.num_weights)

print(
    f"Entradas SamplerQNN ({sampler_qnn.num_inputs}): {sampler_qnn_input}\n"
    f"Pesos SamplerQNN ({sampler_qnn.num_weights}): {sampler_qnn_weights}"
)
```

Salida típica con semilla 42:

```text
Entradas EstimatorQNN (1): [0.77395605]
Pesos EstimatorQNN (1): [0.43887844]
Entradas SamplerQNN (2): [0.85859792 0.69736803]
Pesos SamplerQNN (4): [0.09417735 0.97562235 0.7611397  0.78606431]
```

### 3.2. Forward Pass sin lotes

Cuando se pasa una única muestra de entrada, `batch_size = 1`.

**Ejemplo con `EstimatorQNN`:**

La salida tiene forma `(batch_size, num_observables)`, es decir `(1, 1)` para un único observable:

```python
estimator_qnn_forward = estimator_qnn.forward(
    estimator_qnn_input, estimator_qnn_weights
)

print(f"Salida forward EstimatorQNN: {estimator_qnn_forward}")
print(f"Forma (shape): {estimator_qnn_forward.shape}")
```

Salida esperada:

```text
Salida forward EstimatorQNN: [[0.2970094]]
Forma (shape): (1, 1)
```

**Ejemplo con `SamplerQNN`:**

Sin función `interpret`, la salida tiene forma `(batch_size, 2**num_qubits)`, que para 2 qubits es `(1, 4)`. Sus cuatro componentes corresponden a las probabilidades de los estados $|00\rangle, |01\rangle, |10\rangle, |11\rangle$ y suman 1. Con `interpret`, la forma pasa a ser `(1, output_shape)`.

```python
sampler_qnn_forward = sampler_qnn.forward(
    sampler_qnn_input, sampler_qnn_weights
)

print(f"Salida forward SamplerQNN: {sampler_qnn_forward}")
print(f"Forma (shape): {sampler_qnn_forward.shape}")
```

Salida esperada:

```text
Salida forward SamplerQNN: [[0.01826527 0.25735654 0.5267981  0.19758009]]
Forma (shape): (1, 4)
```

### 3.3. Forward Pass con lotes (batched)

Ambas redes aceptan lotes de muestras de entrada manteniendo fijos los pesos. Esto permite evaluar un conjunto entero en una sola llamada.

**`EstimatorQNN` con lote de 2 muestras:**

```python
# Evaluar dos muestras en lote -> forma (2, 1)
estimator_qnn_forward_batched = estimator_qnn.forward(
    [estimator_qnn_input, estimator_qnn_input], estimator_qnn_weights
)

print(f"Salida forward batched EstimatorQNN:\n{estimator_qnn_forward_batched}")
print(f"Forma (shape): {estimator_qnn_forward_batched.shape}")
```

Salida esperada:

```text
Salida forward batched EstimatorQNN:
[[0.2970094]
 [0.2970094]]
Forma (shape): (2, 1)
```

**`SamplerQNN` con lote de 2 muestras:**

```python
# Evaluar dos muestras en lote -> forma (2, 4)
sampler_qnn_forward_batched = sampler_qnn.forward(
    [sampler_qnn_input, sampler_qnn_input], sampler_qnn_weights
)

print(f"Salida forward batched SamplerQNN:\n{sampler_qnn_forward_batched}")
print(f"Forma (shape): {sampler_qnn_forward_batched.shape}")
```

Salida esperada:

```text
Salida forward batched SamplerQNN:
[[0.01826527 0.25735654 0.5267981  0.19758009]
 [0.01826527 0.25735654 0.5267981  0.19758009]]
Forma (shape): (2, 4)
```

---

## 4. Cómo ejecutar el Backward Pass

El método `backward(input_data, weights)` calcula las derivadas parciales de las salidas de la red mediante reglas de diferenciación cuántica (por defecto, la regla del desplazamiento de parámetros o *parameter-shift rule*):

$$\frac{\partial f(\theta)}{\partial \theta_k} = \frac{f(\theta_k + \frac{\pi}{2}) - f(\theta_k - \frac{\pi}{2})}{2}$$

Devuelve siempre una tupla `(input_gradients, weight_gradients)`. Por defecto, solo calcula gradientes respecto a los pesos (`input_gradients` vale `None`), ya que en modelos puramente cuánticos las entradas son fijas.

Para habilitar también los gradientes respecto a las entradas, se activa el parámetro `input_gradients=True` al instanciar la QNN o modificando el atributo después:

```python
# Al instanciar:
# qnn = EstimatorQNN(..., input_gradients=True)

# O modificando una instancia ya creada:
estimator_qnn.input_gradients = True
```

Activar `input_gradients=True` es **obligatorio** cuando la QNN se integra en una red híbrida de PyTorch mediante `TorchConnector` (Tema 6), puesto que las capas clásicas anteriores a la QNN necesitan recibir el gradiente propagado hacia atrás.

### 4.1. Backward Pass sin gradientes de entrada

**`EstimatorQNN`:**

La forma de `weight_gradients` es `(batch_size, num_observables, num_weights)`.

```python
estimator_qnn_input_grad, estimator_qnn_weight_grad = estimator_qnn.backward(
    estimator_qnn_input, estimator_qnn_weights
)

print(f"Gradientes de entrada EstimatorQNN: {estimator_qnn_input_grad}")
print(f"Gradientes de pesos EstimatorQNN: {estimator_qnn_weight_grad}")
print(f"Forma weight_grad: {estimator_qnn_weight_grad.shape}")
```

Salida esperada:

```text
Gradientes de entrada EstimatorQNN: None
Gradientes de pesos EstimatorQNN: [[[0.63272767]]]
Forma weight_grad: (1, 1, 1)
```

**`SamplerQNN`:**

Sin `interpret`, `weight_gradients` tiene forma `(batch_size, 2**num_qubits, num_weights)`. Con `interpret`, su forma es `(batch_size, output_shape, num_weights)`.

```python
sampler_qnn_input_grad, sampler_qnn_weight_grad = sampler_qnn.backward(
    sampler_qnn_input, sampler_qnn_weights
)

print(f"Gradientes de entrada SamplerQNN: {sampler_qnn_input_grad}")
print(f"Gradientes de pesos SamplerQNN:\n{sampler_qnn_weight_grad}")
print(f"Forma weight_grad: {sampler_qnn_weight_grad.shape}")
```

Salida esperada:

```text
Gradientes de entrada SamplerQNN: None
Gradientes de pesos SamplerQNN:
[[[ 0.00606238 -0.1124595  -0.06856156 -0.09809236]
  [ 0.21167414 -0.09069775  0.06856156 -0.22549618]
  [-0.48846674  0.32499215 -0.32262178  0.09809236]
  [ 0.27073021 -0.12183491  0.32262178  0.22549618]]]
Forma weight_grad: (1, 4, 4)
```

Obsérvese que cada columna de `weight_gradients` en `SamplerQNN` suma aproximadamente 0, porque las probabilidades de todos los resultados siempre suman 1 y, por tanto, $\sum_k \frac{\partial p_k}{\partial \theta_j} = 0$.

### 4.2. Backward Pass con gradientes de entrada

Al activar `input_gradients = True`, ambos tensores de gradiente dejan de ser `None`:

```python
# Habilitar el cálculo de gradientes respecto a las entradas
estimator_qnn.input_gradients = True
sampler_qnn.input_gradients = True
```

**`EstimatorQNN`:** forma de `input_gradients` igual a `(batch_size, num_observables, num_inputs)`:

```python
estimator_qnn_input_grad, estimator_qnn_weight_grad = estimator_qnn.backward(
    estimator_qnn_input, estimator_qnn_weights
)

print(f"Input grad EstimatorQNN: {estimator_qnn_input_grad}, shape: {estimator_qnn_input_grad.shape}")
print(f"Weight grad EstimatorQNN: {estimator_qnn_weight_grad}, shape: {estimator_qnn_weight_grad.shape}")
```

Salida esperada:

```text
Input grad EstimatorQNN: [[[0.3038852]]], shape: (1, 1, 1)
Weight grad EstimatorQNN: [[[0.63272767]]], shape: (1, 1, 1)
```

**`SamplerQNN`:** forma de `input_gradients` igual a `(batch_size, 2**num_qubits, num_inputs)` (o `(batch_size, output_shape, num_inputs)` con `interpret`):

```python
sampler_qnn_input_grad, sampler_qnn_weight_grad = sampler_qnn.backward(
    sampler_qnn_input, sampler_qnn_weights
)

print(f"Input grad SamplerQNN:\n{sampler_qnn_input_grad}\nShape: {sampler_qnn_input_grad.shape}")
print(f"Weight grad SamplerQNN:\n{sampler_qnn_weight_grad}\nShape: {sampler_qnn_weight_grad.shape}")
```

Salida esperada:

```text
Input grad SamplerQNN:
[[[-0.05844702 -0.10621091]
  [ 0.38798796 -0.19544083]
  [-0.34561132  0.09459601]
  [ 0.01607038  0.20705573]]]
Shape: (1, 4, 2)
Weight grad SamplerQNN: ...
Shape: (1, 4, 4)
```

---

## 5. Funcionalidades avanzadas

### 5.1. `EstimatorQNN` con múltiples observables

`EstimatorQNN` admite una lista de observables para producir salidas vectoriales. Por ejemplo, medir simultáneamente $Y^{\otimes n}$ y $Z^{\otimes n}$ duplica la dimensión de salida de 1 a 2:

```python
# Definir un segundo observable Pauli-Z
observable2 = SparsePauliOp.from_list([("Z" * qc1.num_qubits, 1)])

# Instanciar EstimatorQNN con dos observables
estimator_qnn2 = EstimatorQNN(
    circuit=qc1,
    observables=[observable1, observable2],
    input_params=[params1[0]],
    weight_params=[params1[1]],
    estimator=estimator,
)

# Comparar dimensiones entre 1 observable y 2 observables
estimator_qnn_forward2 = estimator_qnn2.forward(
    estimator_qnn_input, estimator_qnn_weights
)
_, estimator_qnn_weight_grad2 = estimator_qnn2.backward(
    estimator_qnn_input, estimator_qnn_weights
)

print(f"Forward 1 observable:  {estimator_qnn_forward.shape}")   # (1, 1)
print(f"Forward 2 observables: {estimator_qnn_forward2.shape}")  # (1, 2)
print(f"Backward 1 observable:  {estimator_qnn_weight_grad.shape}")   # (1, 1, 1)
print(f"Backward 2 observables: {estimator_qnn_weight_grad2.shape}")  # (1, 2, 1)
```

### 5.2. `SamplerQNN` con función `interpret` personalizada

Una función `interpret` muy habitual en clasificación binaria es la **paridad** del número de unos en la cadena de bits medida. Proyecta cualquier entero $x \in \{0, \dots, 2^n - 1\}$ al conjunto $\{0, 1\}$, fijando `output_shape = 2` sin depender del número de qubits:

```python
# Función de paridad: cuenta los '1' en binario y calcula módulo 2
parity = lambda x: "{:b}".format(x).count("1") % 2
output_shape = 2  # Valores posibles de paridad: 0 y 1

# Instanciar SamplerQNN con postprocesado de paridad
sampler_qnn2 = SamplerQNN(
    circuit=qc2,
    input_params=inputs2,
    weight_params=weights2,
    interpret=parity,
    output_shape=output_shape,
    sampler=sampler,
)

# Comparar formas sin interpret vs con interpret
sampler_qnn_forward2 = sampler_qnn2.forward(
    sampler_qnn_input, sampler_qnn_weights
)
_, sampler_qnn_weight_grad2 = sampler_qnn2.backward(
    sampler_qnn_input, sampler_qnn_weights
)

print(f"Forward sin interpret: {sampler_qnn_forward.shape}")       # (1, 4)
print(f"Forward con parity:    {sampler_qnn_forward2.shape}")      # (1, 2)
print(f"Backward sin interpret: {sampler_qnn_weight_grad.shape}")  # (1, 4, 4)
print(f"Backward con parity:    {sampler_qnn_weight_grad2.shape}") # (1, 2, 4)
```

---

## 6. Tabla comparativa y puntos clave

| Característica | `EstimatorQNN` | `SamplerQNN` |
| --- | --- | --- |
| Primitiva subyacente | `BaseEstimatorV2` (`StatevectorEstimator`) | `BaseSamplerV2` (`StatevectorSampler`) |
| Tipo de salida | Valores esperados $\langle O_k \rangle \in [-1, 1]$ | Probabilidades sobre bitstrings o clases (suman 1) |
| Observables | Obligatorio (por defecto $Z^{\otimes n}$) | No utiliza observables |
| Postprocesado `interpret` | No aplica | Opcional (requiere `output_shape` explícito) |
| Forma de `forward` | `(batch_size, num_observables)` | `(batch_size, 2**n)` o `(batch_size, output_shape)` |
| Forma de `weight_grad` | `(batch_size, num_observables, num_weights)` | `(batch_size, out_dim, num_weights)` |
| Forma de `input_grad` | `(batch_size, num_observables, num_inputs)` | `(batch_size, out_dim, num_inputs)` |
| Uso típico | Regresión, clasificación binaria en $\{-1, +1\}$, QCNN | Clasificación multiclase, VQC, qGAN |

### Referencias

* Documentación oficial de Qiskit Machine Learning: [Tutorial 01 - Quantum Neural Networks](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/01_neural_networks.html)
* Primitivas de Qiskit: [Qiskit Primitives API](https://quantum.cloud.ibm.com/docs/api/qiskit/primitives)
