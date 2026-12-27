# Tema 6: Torch Connector y Redes Neuronales Híbridas (Hybrid QNNs)

[Anterior: Tema 5 - PyTorch qGAN Implementation](../Tema5/PyTorchQGAN.md) | [Volver al índice](../README.md) | [Siguiente: Tema 7 - Pegasos Quantum Support Vector Classifier](../Tema7/PegasosQSVC.md)

La clase `TorchConnector` envuelve cualquier `NeuralNetwork` de `qiskit-machine-learning` (`EstimatorQNN` o `SamplerQNN`) como un `torch.nn.Module` estándar de PyTorch. Esto permite entrenar QNN puras con `torch.autograd` y los optimizadores de `torch.optim`, así como incrustar capas cuánticas dentro de arquitecturas clásicas profundas (como redes convolucionales) para construir modelos **híbridos cuántico-clásicos**.

## Índice

1. [Importaciones y configuración inicial](#1-importaciones-y-configuración-inicial)
2. [Parte 1: Clasificación y regresión con `TorchConnector`](#2-parte-1-clasificación-y-regresión-con-torchconnector)
   1. [Clasificación binaria con `EstimatorQNN` y `MSELoss`](#21-clasificación-binaria-con-estimatorqnn-y-mseloss)
   2. [Clasificación binaria con `SamplerQNN` y `CrossEntropyLoss`](#22-clasificación-binaria-con-samplerqnn-y-crossentropyloss)
   3. [Regresión con `EstimatorQNN`](#23-regresión-con-estimatorqnn)
3. [Parte 2: Clasificación de MNIST con una CNN híbrida](#3-parte-2-clasificación-de-mnist-con-una-cnn-híbrida)
   1. [Carga y filtrado del dataset MNIST (dígitos 0 y 1)](#31-carga-y-filtrado-del-dataset-mnist-dígitos-0-y-1)
   2. [Definición de la QNN y arquitectura híbrida `Net`](#32-definición-de-la-qnn-y-arquitectura-híbrida-net)
   3. [Entrenamiento y guardado con `state_dict`](#33-entrenamiento-y-guardado-con-state_dict)
   4. [Carga y evaluación en test](#34-carga-y-evaluación-en-test)
4. [Reglas críticas al trabajar con `TorchConnector`](#4-reglas-críticas-al-trabajar-con-torchconnector)

---

## 1. Importaciones y configuración inicial

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN, SamplerQNN
from qiskit_machine_learning.utils import algorithm_globals
from torch import Tensor
from torch.nn import CrossEntropyLoss, MSELoss
from torch.optim import LBFGS

algorithm_globals.random_seed = 42
estimator = Estimator()
sampler = Sampler()
```

---

## 2. Parte 1: Clasificación y regresión con `TorchConnector`

Generamos el conjunto binario de 20 puntos en $[-1, 1]^2$ separado por $x_0 + x_1 = 0$ y lo convertimos a tensores de PyTorch:

```python
num_inputs = 2
num_samples = 20

X = 2 * algorithm_globals.random.random([num_samples, num_inputs]) - 1
y01 = 1 * (np.sum(X, axis=1) >= 0)  # en {0, 1} para SamplerQNN + CrossEntropyLoss
y = 2 * y01 - 1                      # en {-1, +1} para EstimatorQNN + MSELoss

X_ = Tensor(X)
y01_ = Tensor(y01).reshape(len(y)).long()
y_ = Tensor(y).reshape(len(y), 1)
```

### 2.1. Clasificación binaria con `EstimatorQNN` y `MSELoss`

Un `EstimatorQNN` devuelve valores esperados en $[-1, +1]$ sin capa *softmax* final. Por esa razón, en lugar de `CrossEntropyLoss` (que espera *logits* o probabilidades por clase), entrenamos con `MSELoss(reduction="sum")` respecto a las etiquetas $\{-1, +1\}$.

Para la optimización empleamos `torch.optim.LBFGS`, un algoritmo cuasi-Newton de segundo orden que requiere definir una función `closure()` encargada de poner a cero los gradientes, evaluar la pérdida y lanzar `loss.backward()`:

```python
# Circuito con zz_feature_map y real_amplitudes
feature_map = zz_feature_map(num_inputs)
ansatz = real_amplitudes(num_inputs)
qc = QuantumCircuit(num_inputs)
qc.compose(feature_map, inplace=True)
qc.compose(ansatz, inplace=True)

# Instanciar EstimatorQNN y envolverlo en TorchConnector
qnn1 = EstimatorQNN(
    circuit=qc,
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters,
    estimator=estimator,
)

# Si no se pasan initial_weights, TorchConnector los muestrea uniformemente en [-1, 1]
initial_weights = 0.1 * (2 * algorithm_globals.random.random(qnn1.num_weights) - 1)
model1 = TorchConnector(qnn1, initial_weights=initial_weights)

# Probar un forward sobre una sola muestra
print("Salida inicial:", model1(X_[0, :]))  # tensor([...], grad_fn=<_TorchNNFunctionBackward>)

# Definir optimizador LBFGS y pérdida MSE
optimizer = LBFGS(model1.parameters())
f_loss = MSELoss(reduction="sum")

model1.train()

def closure():
    optimizer.zero_grad()
    loss = f_loss(model1(X_), y_)
    loss.backward()
    print(loss.item())
    return loss

optimizer.step(closure)

# Evaluación (aprox. 80% de exactitud)
model1.eval()
y_predict = [np.sign(model1(Tensor(x)).detach().numpy())[0] for x in X]
print("Accuracy EstimatorQNN:", sum(y_predict == y) / len(y))
```

### 2.2. Clasificación binaria con `SamplerQNN` y `CrossEntropyLoss`

Para conectar un `SamplerQNN` a PyTorch deben cumplirse dos requisitos:

1. Mantener `sparse=False` (valor por defecto), ya que la retropropagación necesita un tensor denso de probabilidades.
2. Si se emplea una función `interpret` personalizada (como `parity`), indicar obligatoriamente `output_shape=2`.

Al obtener un vector de 2 componentes en $[0, 1]$ por muestra, podemos usar `CrossEntropyLoss()` con etiquetas enteras `y01_` en $\{0, 1\}$:

```python
feature_map = zz_feature_map(num_inputs)
ansatz = real_amplitudes(num_inputs, entanglement="linear", reps=1)
qc = QuantumCircuit(num_inputs)
qc.compose(feature_map, inplace=True)
qc.compose(ansatz, inplace=True)

parity = lambda x: "{:b}".format(x).count("1") % 2
output_shape = 2

qnn2 = SamplerQNN(
    circuit=qc,
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters,
    interpret=parity,
    output_shape=output_shape,
    sparse=False,
    sampler=sampler,
)

initial_weights = 0.1 * (2 * algorithm_globals.random.random(qnn2.num_weights) - 1)
model2 = TorchConnector(qnn2, initial_weights)

optimizer = LBFGS(model2.parameters())
f_loss = CrossEntropyLoss()

model2.train()

def closure():
    optimizer.zero_grad(set_to_none=True)
    loss = f_loss(model2(X_), y01_)
    loss.backward()
    print(loss.item())
    return loss

optimizer.step(closure)

# Evaluación con argmax sobre las dos salidas (aprox. 80% de exactitud)
model2.eval()
y_predict = [np.argmax(model2(Tensor(x)).detach().numpy()) for x in X]
print("Accuracy SamplerQNN:", sum(y_predict == y01) / len(y01))
```

### 2.3. Regresión con `EstimatorQNN`

Replicamos el problema de regresión de la función $f(x) = \sin(x)$ con ruido en $[-\pi, \pi]$ usando un circuito de 1 qubit ($R_y(x)$ seguida de $R_y(y)$) entrenado mediante `TorchConnector` + `LBFGS` + `MSELoss`:

```python
num_samples = 20
eps = 0.2
lb, ub = -np.pi, np.pi
f = lambda x: np.sin(x)

X_reg = (ub - lb) * algorithm_globals.random.random([num_samples, 1]) + lb
y_reg = f(X_reg) + eps * (2 * algorithm_globals.random.random([num_samples, 1]) - 1)

# Circuito de 1 qubit: feature_map Ry(x) + ansatz Ry(y)
param_x = Parameter("x")
param_y = Parameter("y")
qc_reg = QuantumCircuit(1)
qc_reg.ry(param_x, 0)
qc_reg.ry(param_y, 0)

qnn3 = EstimatorQNN(
    circuit=qc_reg,
    input_params=[param_x],
    weight_params=[param_y],
    estimator=estimator,
)

initial_weights = 0.1 * (2 * algorithm_globals.random.random(qnn3.num_weights) - 1)
model3 = TorchConnector(qnn3, initial_weights)

optimizer = LBFGS(model3.parameters())
f_loss = MSELoss(reduction="sum")
model3.train()

def closure():
    optimizer.zero_grad(set_to_none=True)
    loss = f_loss(model3(Tensor(X_reg)), Tensor(y_reg))
    loss.backward()
    return loss

optimizer.step(closure)

# Trazar la función objetivo y la curva aprendida
model3.eval()
grid = np.linspace(lb, ub)
y_hat = [model3(Tensor([x])).detach().numpy()[0] for x in grid]
plt.plot(grid, f(grid), "r--", label="sin(x)")
plt.plot(X_reg, y_reg, "bo", label="Datos")
plt.plot(grid, y_hat, "g-", label="TorchConnector QNN")
plt.legend()
plt.show()
```

La pérdida cuadrática desciende de ~14.86 a ~0.22 en un único paso de `LBFGS`.

---

## 3. Parte 2: Clasificación de MNIST con una CNN híbrida

El potencial real de `TorchConnector` aparece al intercalar una capa cuántica dentro de una red neuronal profunda clásica. En este ejemplo construimos un clasificador binario de imágenes manuscritas (dígitos `0` y `1` de MNIST) donde una CNN clásica extrae 2 características compactas, una `EstimatorQNN` de 2 qubits las procesa cuánticamente y una capa lineal final produce la salida para las dos clases.

### 3.1. Carga y filtrado del dataset MNIST (dígitos 0 y 1)

Seleccionamos 100 muestras por clase para entrenamiento (200 imágenes) y 50 por clase para test (100 imágenes), con `batch_size = 1`:

```python
import torch.nn.functional as F
import torch.optim as optim
from torch import cat, manual_seed, no_grad
from torch.nn import Conv2d, Dropout2d, Linear, Module, NLLLoss
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

manual_seed(42)
batch_size = 1

# Conjunto de entrenamiento: 100 ceros y 100 unos
n_train = 100
X_train = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.Compose([transforms.ToTensor()]),
)
idx_train = np.append(
    np.where(X_train.targets == 0)[0][:n_train],
    np.where(X_train.targets == 1)[0][:n_train],
)
X_train.data = X_train.data[idx_train]
X_train.targets = X_train.targets[idx_train]
train_loader = DataLoader(X_train, batch_size=batch_size, shuffle=True)

# Conjunto de test: 50 ceros y 50 unos
n_test = 50
X_test = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.Compose([transforms.ToTensor()]),
)
idx_test = np.append(
    np.where(X_test.targets == 0)[0][:n_test],
    np.where(X_test.targets == 1)[0][:n_test],
)
X_test.data = X_test.data[idx_test]
X_test.targets = X_test.targets[idx_test]
test_loader = DataLoader(X_test, batch_size=batch_size, shuffle=True)
```

### 3.2. Definición de la QNN y arquitectura híbrida `Net`

Como la QNN recibe su entrada de la capa clásica `fc2`, resulta **obligatorio** instanciarla con `input_gradients=True`. Sin este parámetro, la regla de la cadena se corta en la capa cuántica y las capas convolucionales y lineales previas (`conv1`, `conv2`, `fc1`, `fc2`) no reciben gradientes ni actualizan sus pesos.

```python
def create_qnn():
    feature_map = zz_feature_map(2)
    ansatz = real_amplitudes(2, reps=1)
    qc = QuantumCircuit(2)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    # IMPRESCINDIBLE: input_gradients=True para propagar gradientes hacia la CNN clásica
    return EstimatorQNN(
        circuit=qc,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
        estimator=estimator,
    )

class Net(Module):
    def __init__(self, qnn):
        super().__init__()
        self.conv1 = Conv2d(1, 2, kernel_size=5)     # 28x28 -> 24x24 -> pool 12x12
        self.conv2 = Conv2d(2, 16, kernel_size=5)    # 12x12 -> 8x8 -> pool 4x4 (16*4*4 = 256)
        self.dropout = Dropout2d()
        self.fc1 = Linear(256, 64)
        self.fc2 = Linear(64, 2)                     # Reduce a 2 entradas para la QNN de 2 qubits
        self.qnn = TorchConnector(qnn)               # Capa cuántica (salida escalar de dimensión 1)
        self.fc3 = Linear(1, 1)                      # Proyección final

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout(x)
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.qnn(x)
        x = self.fc3(x)
        return cat((x, 1 - x), -1)                   # Vector de 2 clases [x, 1 - x]

qnn4 = create_qnn()
model4 = Net(qnn4)
```

Flujo de dimensiones por muestra:

```text
Imagen (1, 28, 28) -> Conv1+Pool (2, 12, 12) -> Conv2+Pool (16, 4, 4)
-> Flatten (256) -> FC1 (64) -> FC2 (2) -> QNN 2 qubits (1) -> FC3 (1) -> [x, 1-x] (2)
```

### 3.3. Entrenamiento y guardado con `state_dict`

Entrenamos 10 épocas con `Adam(lr=0.001)` y `NLLLoss()`, y guardamos los pesos siguiendo la convención estándar de PyTorch (`torch.save(model.state_dict(), ...)`):

```python
optimizer = optim.Adam(model4.parameters(), lr=0.001)
loss_func = NLLLoss()

epochs = 10
loss_list = []
model4.train()

for epoch in range(epochs):
    total_loss = []
    for data, target in train_loader:
        optimizer.zero_grad(set_to_none=True)
        output = model4(data)
        loss = loss_func(output, target)
        loss.backward()
        optimizer.step()
        total_loss.append(loss.item())
    loss_list.append(sum(total_loss) / len(total_loss))
    print(f"Época [{epoch + 1}/{epochs}] - Loss: {loss_list[-1]:.4f}")

# Guardar pesos (incluye tanto los pesos clásicos de PyTorch como los parámetros de la QNN)
torch.save(model4.state_dict(), "model4.pt")
```

### 3.4. Carga y evaluación en test

Un beneficio práctico de guardar solo el `state_dict()` es la portabilidad entre backends: se puede entrenar el modelo en un simulador local y cargarlo en una QNN respaldada por hardware cuántico real (o al revés), siempre que el circuito mantenga el mismo número de parámetros.

```python
# Reconstruir la arquitectura y cargar el estado guardado
qnn5 = create_qnn()
model5 = Net(qnn5)
model5.load_state_dict(torch.load("model4.pt", weights_only=True))

# Evaluar en el conjunto de test
model5.eval()
test_losses = []
correct = 0

with no_grad():
    for data, target in test_loader:
        output = model5(data)
        if len(output.shape) == 1:
            output = output.reshape(1, *output.shape)
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        test_losses.append(loss_func(output, target).item())

test_acc = 100.0 * correct / (len(test_loader) * batch_size)
print(f"Test Loss: {sum(test_losses) / len(test_losses):.4f} | Test Accuracy: {test_acc:.1f}%")
```

En el subconjunto binario `0` vs `1` de MNIST, la red híbrida alcanza habitualmente un **100% de exactitud** en test tras 10 épocas.

---

## 4. Reglas críticas al trabajar con `TorchConnector`

* **Gradientes de entrada en redes híbridas:** activar siempre `input_gradients=True` en la QNN si existe alguna capa entrenable antes de ella.
* **Salida densa en `SamplerQNN`:** mantener `sparse=False` y fijar `output_shape` cuando se use `interpret`.
* **Serialización:** los modelos basados en `TorchConnector` no utilizan `model.save()` de Qiskit, sino `torch.save(model.state_dict(), path)` y `model.load_state_dict(...)` (detalle ampliado en el [Tema 9](../Tema9/SavingLoadingModels.md)).
* **Cuidado con `NLLLoss`:** en el ejemplo didáctico del tutorial se aplica `NLLLoss` directamente sobre `[x, 1 - x]` (que no son log-probabilidades, motivo por el cual la pérdida alcanza valores negativos como `-3.32`). En producción conviene anteponer `F.log_softmax(..., dim=-1)` o usar `CrossEntropyLoss` sobre los *logits* brutos.

### Referencias

* Documentación oficial: [Tutorial 05 - Torch Connector and Hybrid QNNs](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/05_torch_connector.html)
* PyTorch Autograd: [A Gentle Introduction to `torch.autograd`](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
