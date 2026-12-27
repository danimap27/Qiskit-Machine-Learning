# Tema 5: Implementación de una qGAN con PyTorch

[Anterior: Tema 4 - Quantum Kernel Machine Learning](../Tema4/QuantumKernelMachineLearning.md) | [Volver al índice](../README.md) | [Siguiente: Tema 6 - Torch Connector and Hybrid QNNs](../Tema6/TorchConnectorHybridQNNs.md)

En este tema se construye paso a paso una Red Generativa Adversarial Cuántica (**qGAN**, *Quantum Generative Adversarial Network*) híbrida con `qiskit-machine-learning` y PyTorch, basada en el trabajo de Zoufal, Lucchi y Woerner (2019). El objetivo consiste en entrenar un circuito cuántico parametrizado para que aprenda una distribución de probabilidad clásica y la cargue directamente en un estado cuántico con un número polinómico de puertas.

## Índice

1. [Fundamentos de las qGAN](#1-fundamentos-de-las-qgan)
   1. [Carga eficiente de distribuciones en estados cuánticos](#11-carga-eficiente-de-distribuciones-en-estados-cuánticos)
2. [Datos y discretización](#2-datos-y-discretización)
3. [Definición de las redes](#3-definición-de-las-redes)
   1. [Ansatz del generador cuántico](#31-ansatz-del-generador-cuántico)
   2. [Generador cuántico con `SamplerQNN` y `TorchConnector`](#32-generador-cuántico-con-samplerqnn-y-torchconnector)
   3. [Discriminador clásico en PyTorch](#33-discriminador-clásico-en-pytorch)
4. [Configuración del entrenamiento adversarial](#4-configuración-del-entrenamiento-adversarial)
   1. [Función de pérdida diferenciable](#41-función-de-pérdida-diferenciable)
   2. [Optimizadores Adam](#42-optimizadores-adam)
   3. [Monitorización de pérdida y entropía relativa](#43-monitorización-de-pérdida-y-entropía-relativa)
5. [Bucle de entrenamiento](#5-bucle-de-entrenamiento)
6. [Evaluación mediante Funciones de Distribución Acumulada (CDF)](#6-evaluación-mediante-funciones-de-distribución-acumulada-cdf)
7. [Puntos clave y aplicaciones](#7-puntos-clave-y-aplicaciones)

---

## 1. Fundamentos de las qGAN

Una **qGAN** es un algoritmo generativo híbrido cuántico-clásico compuesto por dos modelos que compiten entre sí en un juego minimax:

* **Generador cuántico $G_{\boldsymbol{\theta}}$:** un circuito cuántico parametrizado (*ansatz*) que prepara un estado cuántico cuyas probabilidades de medición aproximan la distribución de datos objetivo.
* **Discriminador clásico $D_{\boldsymbol{\phi}}$:** una red neuronal clásica entrenada para distinguir si una muestra proviene de la distribución real o de la distribución generada por $G_{\boldsymbol{\theta}}$.

Ambos se actualizan de forma alternada: el generador ajusta sus rotaciones $\boldsymbol{\theta}$ para engañar al discriminador, mientras que el discriminador ajusta sus pesos $\boldsymbol{\phi}$ para separar mejor los datos reales de los generados.

### 1.1. Carga eficiente de distribuciones en estados cuánticos

Muchos algoritmos cuánticos con ventaja potencial (como estimación de amplitudes para valoración de opciones financieras o integración Monte Carlo cuántica) presuponen disponer de un estado cuántico que codifique una distribución de probabilidad discreta:

$$|g_{\boldsymbol{\theta}}\rangle = \sum_{j=0}^{2^n - 1} \sqrt{p_{\boldsymbol{\theta}}^{j}}\,|j\rangle$$

donde $p_{\boldsymbol{\theta}}^{j}$ es la probabilidad de observar el estado base $|j\rangle$ al medir los $n$ qubits.

Preparar un estado arbitrario de $n$ qubits de forma exacta requiere en el caso general $\mathcal{O}(2^n)$ puertas cuánticas, lo cual anularía la ventaja del algoritmo posterior. Entrenar una qGAN permite aproximar la distribución objetivo empleando un circuito de profundidad polinómica, $\mathcal{O}(\text{poly}(n))$ puertas.

---

## 2. Datos y discretización

Como distribución objetivo utilizamos una distribución normal bivariante continua ($\mu = (0, 0)$, $\Sigma = I_2$) evaluada sobre una rejilla discreta en $[-2, 2]^2$.

La resolución de la discretización depende directamente del número de qubits:

* Si asignamos 3 qubits a cada dimensión, representamos $2^3 = 8$ valores discretos por eje.
* Para $d = 2$ dimensiones necesitamos $n = 2 \times \log_2(8) = 6$ qubits, que generan $2^6 = 64$ estados base $|000000\rangle, \dots, |111111\rangle$.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from qiskit_machine_learning.utils import algorithm_globals
from scipy.stats import multivariate_normal

# Fijar semillas en Qiskit y PyTorch
algorithm_globals.random_seed = 123456
_ = torch.manual_seed(123456)

# Dimensiones y número total de qubits: 2 * log2(8) = 6 qubits
num_dim = 2
num_discrete_values = 8
num_qubits = num_dim * int(np.log2(num_discrete_values))

# Discretizar la densidad normal 2D sobre la rejilla [-2, 2]^2 (64 puntos)
coords = np.linspace(-2, 2, num_discrete_values)
rv = multivariate_normal(
    mean=[0.0, 0.0],
    cov=[[1, 0], [0, 1]],
    seed=algorithm_globals.random_seed,
)
grid_elements = np.transpose(
    [np.tile(coords, len(coords)), np.repeat(coords, len(coords))]
)
prob_data = rv.pdf(grid_elements)
prob_data = prob_data / np.sum(prob_data)  # Normalizar para que sume 1

# Visualizar la distribución objetivo en 3D
mesh_x, mesh_y = np.meshgrid(coords, coords)
grid_shape = (num_discrete_values, num_discrete_values)

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"projection": "3d"})
prob_grid = np.reshape(prob_data, grid_shape)
surf = ax.plot_surface(
    mesh_x, mesh_y, prob_grid, cmap=cm.coolwarm, linewidth=0, antialiased=False
)
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.show()
```

---

## 3. Definición de las redes

### 3.1. Ansatz del generador cuántico

Partimos de una superposición uniforme aplicando puertas Hadamard sobre los 6 qubits, $H^{\otimes 6}|0\rangle^{\otimes 6}$, y encadenamos un *ansatz* `efficient_su2` con `reps = 6`. Cada bloque aplica rotaciones $R_y$ y $R_z$ por qubit junto con puertas de entrelazamiento `CX`.

Con 6 qubits, 2 rotaciones por qubit y $6 + 1 = 7$ capas de rotaciones, el circuito tiene $6 \times 2 \times 7 = 84$ parámetros entrenables:

```python
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2

qc = QuantumCircuit(num_qubits)
# Inicializar en superposición uniforme
qc.h(qc.qubits)

# Añadir ansatz hardware-efficient de 6 repeticiones
ansatz = efficient_su2(num_qubits, reps=6)
qc.compose(ansatz, inplace=True)

print("Número de parámetros entrenables:", qc.num_parameters)  # 84
qc.decompose().draw(output="mpl", style="clifford")
```

### 3.2. Generador cuántico con `SamplerQNN` y `TorchConnector`

El generador cuántico no recibe características de entrada (`input_params=[]`): sus únicos parámetros son los 84 pesos del circuito (`weight_params=qc.parameters`). Al ejecutar `SamplerQNN` con `StatevectorSampler` y `sparse=False`, devuelve un vector denso con las 64 probabilidades exactas $p_{\boldsymbol{\theta}}^j$. Envolvemos esta QNN en `TorchConnector` para poder integrarla con `torch.autograd` y `torch.optim`:

```python
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import SamplerQNN

sampler = Sampler()

def create_generator() -> TorchConnector:
    qnn = SamplerQNN(
        circuit=qc,
        sampler=sampler,
        input_params=[],
        weight_params=qc.parameters,
        sparse=False,
    )
    initial_weights = algorithm_globals.random.random(qc.num_parameters)
    return TorchConnector(qnn, initial_weights)
```

### 3.3. Discriminador clásico en PyTorch

El discriminador es un perceptrón multicapa sencillo que recibe un punto 2D de la rejilla y devuelve mediante una sigmoide la probabilidad $D_{\boldsymbol{\phi}}(x_j) \in (0, 1)$ de que pertenezca a la distribución real:

```python
from torch import nn

class Discriminator(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.linear_input = nn.Linear(input_size, 20)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.linear20 = nn.Linear(20, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_input(x)
        x = self.leaky_relu(x)
        x = self.linear20(x)
        x = self.sigmoid(x)
        return x

# Instanciar generador y discriminador
generator = create_generator()
discriminator = Discriminator(num_dim)
```

---

## 4. Configuración del entrenamiento adversarial

### 4.1. Función de pérdida diferenciable

Tanto el generador como el discriminador se optimizan mediante la entropía cruzada binaria ponderada por las probabilidades $w_j$ de cada estado de la rejilla:

$$\mathcal{L}(\boldsymbol{\theta}, \boldsymbol{\phi}) = -\sum_{j=0}^{2^n - 1} w_j \left[ y_j \log\big(D_{\boldsymbol{\phi}}(x_j)\big) + (1 - y_j) \log\big(1 - D_{\boldsymbol{\phi}}(x_j)\big) \right]$$

* Para el **generador**, $w_j = p_{\boldsymbol{\theta}}^j$ y $y_j = 1$ (quiere maximizar la probabilidad de que el discriminador acepte sus muestras como reales).
* Para el **discriminador**, la pérdida es la media de evaluar datos reales ($w_j = p_{\text{real}}^j$, $y_j = 1$) y datos generados ($w_j = p_{\boldsymbol{\theta}}^j$, $y_j = 0$).

La función `binary_cross_entropy` integrada en PyTorch trata el argumento de pesos como constante y no propaga gradientes respecto a `w`. Como en la pérdida del generador los pesos `w` son precisamente la salida del circuito cuántico `gen_dist`, implementamos la pérdida manualmente con tensores de PyTorch:

```python
def adversarial_loss(inputs: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    bce_loss = target * torch.log(inputs) + (1 - target) * torch.log(1 - inputs)
    weighted_loss = w * bce_loss
    return -torch.sum(weighted_loss)
```

### 4.2. Optimizadores Adam

Empleamos Adam para ambas redes con tasa de aprendizaje $0.01$, momentos $\beta_1 = 0.7$, $\beta_2 = 0.999$ y decaimiento de pesos (*weight decay*) de $0.005$:

```python
from torch.optim import Adam

lr = 0.01
b1 = 0.7
b2 = 0.999

generator_optimizer = Adam(
    generator.parameters(), lr=lr, betas=(b1, b2), weight_decay=0.005
)
discriminator_optimizer = Adam(
    discriminator.parameters(), lr=lr, betas=(b1, b2), weight_decay=0.005
)
```

### 4.3. Monitorización de pérdida y entropía relativa

En una GAN las funciones de pérdida oscilan por naturaleza y no bastan por sí solas para juzgar la calidad de la distribución generada. Por ello medimos en cada época la **entropía relativa** (divergencia de Kullback-Leibler) entre la distribución generada $p_{\boldsymbol{\theta}}$ y la distribución real $p_{\text{real}}$:

$$D_{\text{KL}}(p_{\boldsymbol{\theta}} \,\|\, p_{\text{real}}) = \sum_{j} p_{\boldsymbol{\theta}}^j \log \frac{p_{\boldsymbol{\theta}}^j}{p_{\text{real}}^j}$$

Cuanto más se acerca $D_{\text{KL}}$ a 0, mejor reproduce el generador la distribución objetivo.

```python
from IPython.display import clear_output

def plot_training_progress():
    if len(generator_loss_values) < 2:
        return
    clear_output(wait=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))

    ax1.set_title("Pérdidas durante el entrenamiento")
    ax1.plot(generator_loss_values, label="Generador", color="royalblue")
    ax1.plot(discriminator_loss_values, label="Discriminador", color="magenta")
    ax1.legend(loc="best")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida")
    ax1.grid()

    ax2.set_title("Entropía relativa (KL)")
    ax2.plot(entropy_values)
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Entropía relativa")
    ax2.grid()

    plt.show()
```

---

## 5. Bucle de entrenamiento

Durante cada una de las 50 épocas:

1. Se evalúa el discriminador sobre los 64 puntos de la rejilla (`disc_value`) y el generador cuántico sin entradas (`generator(torch.tensor([]))`).
2. Se actualiza el **generador** usando `retain_graph=True` para conservar el grafo de `disc_value` hasta el paso inmediato del discriminador.
3. Se actualiza el **discriminador** desacoplando la distribución generada con `gen_dist.detach()` para no volver a propagar gradientes hacia el circuito cuántico.
4. Se registra la divergencia KL mediante `scipy.stats.entropy`.

```python
import time
from scipy.stats import entropy

n_epochs = 50
num_qnn_outputs = num_discrete_values ** num_dim  # 64

generator_loss_values = []
discriminator_loss_values = []
entropy_values = []

valid = torch.ones(num_qnn_outputs, 1, dtype=torch.float)
fake = torch.zeros(num_qnn_outputs, 1, dtype=torch.float)
real_dist = torch.tensor(prob_data, dtype=torch.float).reshape(-1, 1)
samples = torch.tensor(grid_elements, dtype=torch.float)

start = time.time()
for epoch in range(n_epochs):
    # Evaluar discriminador y generador cuántico
    disc_value = discriminator(samples)
    gen_dist = generator(torch.tensor([])).reshape(-1, 1)

    # 1) Paso del generador
    generator_optimizer.zero_grad()
    generator_loss = adversarial_loss(disc_value, valid, gen_dist)
    generator_loss_values.append(generator_loss.detach().item())
    generator_loss.backward(retain_graph=True)
    generator_optimizer.step()

    # 2) Paso del discriminador
    discriminator_optimizer.zero_grad()
    real_loss = adversarial_loss(disc_value, valid, real_dist)
    fake_loss = adversarial_loss(disc_value, fake, gen_dist.detach())
    discriminator_loss = (real_loss + fake_loss) / 2
    discriminator_loss_values.append(discriminator_loss.detach().item())
    discriminator_loss.backward()
    discriminator_optimizer.step()

    # 3) Entropía relativa respecto a la distribución real
    entropy_value = entropy(gen_dist.detach().squeeze().numpy(), prob_data)
    entropy_values.append(entropy_value)

    plot_training_progress()

print(f"Entrenamiento completado en {time.time() - start:0.2f} s")
```

En simulación local de 6 qubits con 84 parámetros, 50 épocas tardan alrededor de 3 minutos y la entropía relativa cae de forma sostenida hacia valores cercanos a cero.

---

## 6. Evaluación mediante Funciones de Distribución Acumulada (CDF)

Una vez entrenado el generador, desactivamos `autograd` con `torch.no_grad()` y comparamos la Función de Distribución Acumulada (CDF) generada frente a la real y su diferencia puntual:

```python
with torch.no_grad():
    generated_probabilities = generator().numpy()

fig = plt.figure(figsize=(18, 9))

# CDF generada por el circuito cuántico
gen_prob_grid = np.reshape(np.cumsum(generated_probabilities), grid_shape)
ax1 = fig.add_subplot(1, 3, 1, projection="3d")
ax1.set_title("CDF Generada")
ax1.plot_surface(mesh_x, mesh_y, gen_prob_grid, linewidth=0, antialiased=False, cmap=cm.coolwarm)
ax1.set_zlim(-0.05, 1.05)

# CDF real
real_prob_grid = np.reshape(np.cumsum(prob_data), grid_shape)
ax2 = fig.add_subplot(1, 3, 2, projection="3d")
ax2.set_title("CDF Real")
ax2.plot_surface(mesh_x, mesh_y, real_prob_grid, linewidth=0, antialiased=False, cmap=cm.coolwarm)
ax2.set_zlim(-0.05, 1.05)

# Diferencia entre ambas CDF (escala ampliada en eje Z)
ax3 = fig.add_subplot(1, 3, 3, projection="3d")
ax3.set_title("Diferencia entre CDFs")
ax3.plot_surface(
    mesh_x, mesh_y, real_prob_grid - gen_prob_grid, linewidth=2, antialiased=False, cmap=cm.coolwarm
)
ax3.set_zlim(-0.05, 0.1)
plt.show()
```

---

## 7. Puntos clave y aplicaciones

* Una qGAN entrena un circuito variacional de profundidad polinómica para preparar aproximadamente el estado cuántico $|g_{\boldsymbol{\theta}}\rangle$ asociado a una distribución empírica o analítica.
* Al conectar `SamplerQNN` mediante `TorchConnector`, todo el entrenamiento adversarial se controla con el flujo estándar de PyTorch (`Adam`, `backward`, `detach`).
* Esta técnica constituye un paso previo clave en finanzas cuánticas, por ejemplo en la valoración de derivados europeos mediante estimación de amplitudes cuántica (*Option Pricing with qGANs*).

### Referencias

* Zoufal, C., Lucchi, A., & Woerner, S. (2019). *Quantum Generative Adversarial Networks for learning and loading random distributions*. npj Quantum Information, 5, 103. [arXiv:1904.00043](https://arxiv.org/abs/1904.00043)
* Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
* Documentación oficial: [Tutorial 04 - PyTorch qGAN Implementation](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/04_torch_qgan.html)
