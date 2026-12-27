# Tema 9: Guardado, Carga y Entrenamiento Continuo de Modelos

[Anterior: Tema 8 - Quantum Kernel Training](../Tema8/QuantumKernelTraining.md) | [Volver al índice](../README.md) | [Siguiente: Tema 10 - Effective Dimension](../Tema10/EffectiveDimension.md)

Entrenar circuitos cuánticos variacionales en simuladores grandes o en hardware cuántico real en la nube consume tiempo y recursos significativos. En este tema se explica cómo serializar modelos de `qiskit-machine-learning`, recargarlos en otra sesión o sobre otra primitiva (por ejemplo, pasar de hardware real a simulador local para inferencia) y reanudar el entrenamiento desde los pesos previamente aprendidos mediante `warm_start`. También se resume la convención recomendada para modelos híbridos con PyTorch.

## Índice

1. [Importaciones y primitivas](#1-importaciones-y-primitivas)
2. [Preparación del conjunto de datos](#2-preparación-del-conjunto-de-datos)
3. [Entrenamiento inicial y guardado del modelo](#3-entrenamiento-inicial-y-guardado-del-modelo)
4. [Carga del modelo y entrenamiento continuo (`warm_start`)](#4-carga-del-modelo-y-entrenamiento-continuo-warm_start)
5. [Evaluación e inspección de errores](#5-evaluación-e-inspección-de-errores)
6. [Guardado y carga en modelos híbridos con PyTorch](#6-guardado-y-carga-en-modelos-híbridos-con-pytorch)

---

## 1. Importaciones y primitivas

Instanciamos dos primitivas `StatevectorSampler` independientes (`sampler1` y `sampler2`) para simular el escenario habitual de iniciar el ajuste en un backend y continuarlo o hacer inferencia en otro distinto:

```python
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

algorithm_globals.random_seed = 42

# Dos primitivas independientes para ilustrar el cambio de backend tras cargar el modelo
sampler1 = Sampler()
sampler2 = Sampler()
```

---

## 2. Preparación del conjunto de datos

Generamos 40 puntos bidimensionales en $[-1, 1]^2$, etiquetados como `1` si $x_0 + x_1 \ge 0$ y `0` en caso contrario. Escalamos las características a $[0, 1]$ con `MinMaxScaler`, convertimos las etiquetas a formato denso *one-hot* (`sparse_output=False`) y reservamos 30 muestras para entrenamiento y 10 para test:

```python
num_samples = 40
num_features = 2

# Generar muestras aleatorias y etiquetas binarias
features = 2 * algorithm_globals.random.random([num_samples, num_features]) - 1
labels = 1 * (np.sum(features, axis=1) >= 0)  # en {0, 1}

# Normalizar características al intervalo [0, 1]
features = MinMaxScaler().fit_transform(features)

# Convertir etiquetas 1D -> matriz 2D (40, 1) -> formato one-hot denso (40, 2)
labels = OneHotEncoder(sparse_output=False).fit_transform(labels.reshape(-1, 1))

# Dividir en 30 muestras de entrenamiento y 10 de prueba
train_features, test_features, train_labels, test_labels = train_test_split(
    features, labels, train_size=30, random_state=algorithm_globals.random_seed
)

def plot_dataset():
    plt.scatter(
        train_features[np.where(train_labels[:, 0] == 0), 0],
        train_features[np.where(train_labels[:, 0] == 0), 1],
        marker="o", color="b", label="Clase 0 train",
    )
    plt.scatter(
        train_features[np.where(train_labels[:, 0] == 1), 0],
        train_features[np.where(train_labels[:, 0] == 1), 1],
        marker="o", color="g", label="Clase 1 train",
    )
    plt.scatter(
        test_features[np.where(test_labels[:, 0] == 0), 0],
        test_features[np.where(test_labels[:, 0] == 0), 1],
        marker="o", facecolors="w", edgecolors="b", label="Clase 0 test",
    )
    plt.scatter(
        test_features[np.where(test_labels[:, 0] == 1), 0],
        test_features[np.where(test_labels[:, 0] == 1), 1],
        marker="o", facecolors="w", edgecolors="g", label="Clase 1 test",
    )
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
    plt.plot([1, 0], [0, 1], "--", color="black")
```

---

## 3. Entrenamiento inicial y guardado del modelo

Dividimos el entrenamiento en dos fases: una primera fase de `maxiter = 20` iteraciones (dibujada en naranja) y una segunda fase de 80 iteraciones tras recargar el archivo guardado (dibujada en morado), sumando 100 iteraciones totales.

```python
maxiter = 20
objective_values = []

def callback_graph(_, objective_value):
    clear_output(wait=True)
    objective_values.append(objective_value)

    plt.title("Función objetivo durante el entrenamiento en dos fases")
    plt.xlabel("Iteración")
    plt.ylabel("Función objetivo")

    # Fase 1: primeras 20 iteraciones (naranja)
    stage1_len = np.min((len(objective_values), maxiter))
    stage1_x = np.linspace(1, stage1_len, stage1_len)
    stage1_y = objective_values[:stage1_len]

    # Fase 2: iteraciones reanudadas tras cargar el modelo (morado)
    stage2_len = np.max((0, len(objective_values) - maxiter))
    stage2_x = np.linspace(maxiter, maxiter + stage2_len - 1, stage2_len)
    stage2_y = objective_values[maxiter : maxiter + stage2_len]

    plt.plot(stage1_x, stage1_y, color="orange", label="Fase 1")
    if stage2_len > 0:
        plt.plot(stage2_x, stage2_y, color="purple", label="Fase 2 (reanudada)")
    plt.legend()
    plt.show()

# Definir ansatz, punto inicial y clasificador VQC
ansatz = real_amplitudes(num_features)
initial_point = np.asarray([0.5] * ansatz.num_parameters)

original_classifier = VQC(
    ansatz=ansatz,
    optimizer=COBYLA(maxiter=maxiter),
    initial_point=initial_point,
    callback=callback_graph,
    sampler=sampler1,
)

# Entrenar fase 1 (20 iteraciones)
plt.rcParams["figure.figsize"] = (12, 6)
original_classifier.fit(train_features, train_labels)

print("Train score (fase 1):", original_classifier.score(train_features, train_labels))  # ~0.80
print("Test score (fase 1): ", original_classifier.score(test_features, test_labels))    # ~0.80

# Guardar el modelo completo en disco (no añade extensión automáticamente)
original_classifier.to_dill("vqc_classifier.model")
```

> **Nota de API (`to_dill` vs `save`):** los algoritmos entrenables de `qiskit-machine-learning` (`VQC`, `VQR`, `NeuralNetworkClassifier`, `NeuralNetworkRegressor`, `QSVC`, `QSVR`, `PegasosQSVC`) serializan su estado con `dill`. En la versión 0.9 se recomiendan los métodos explícitos `to_dill(file_name)` y `Clase.from_dill(file_name)`, aunque los alias históricos `save()` y `load()` siguen presentes. Por seguridad, nunca cargues archivos `.model` o `.dill` procedentes de fuentes no confiables.

---

## 4. Carga del modelo y entrenamiento continuo (`warm_start`)

Para recargar el modelo se invoca el método de clase `VQC.from_dill(...)`. Después configuramos tres propiedades antes de volver a llamar a `.fit()`:

1. **`warm_start = True`:** obliga a `.fit()` a partir de los pesos aprendidos en la fase anterior en lugar de reiniciarlos aleatoriamente o desde `initial_point`.
2. **`neural_network.sampler = sampler2`:** reemplaza la primitiva subyacente por otro simulador o backend cuántico.
3. **`optimizer = COBYLA(maxiter=80)`:** sustituye el optimizador o amplía su presupuesto de iteraciones.

```python
# Cargar el modelo desde disco
loaded_classifier = VQC.from_dill("vqc_classifier.model")

# Activar entrenamiento incremental y reasignar primitiva y optimizador
loaded_classifier.warm_start = True
loaded_classifier.neural_network.sampler = sampler2
loaded_classifier.optimizer = COBYLA(maxiter=80)

# Reanudar entrenamiento desde los pesos guardados
loaded_classifier.fit(train_features, train_labels)

print("Train score (fase 2):", loaded_classifier.score(train_features, train_labels))
print("Test score (fase 2): ", loaded_classifier.score(test_features, test_labels))
```

---

## 5. Evaluación e inspección de errores

Predecimos sobre entrenamiento y prueba y rodeamos con círculos rojos las muestras clasificadas incorrectamente:

```python
train_predicts = loaded_classifier.predict(train_features)
test_predicts = loaded_classifier.predict(test_features)

plt.rcParams["figure.figsize"] = (6, 4)
plot_dataset()

# Destacar errores en entrenamiento
plt.scatter(
    train_features[np.all(train_labels != train_predicts, axis=1), 0],
    train_features[np.all(train_labels != train_predicts, axis=1), 1],
    s=200, facecolors="none", edgecolors="r", linewidths=2,
)

# Destacar errores en test
plt.scatter(
    test_features[np.all(test_labels != test_predicts, axis=1), 0],
    test_features[np.all(test_labels != test_predicts, axis=1), 1],
    s=200, facecolors="none", edgecolors="r", linewidths=2,
)
plt.show()
```

---

## 6. Guardado y carga en modelos híbridos con PyTorch

Cuando el modelo combina capas de PyTorch con una QNN envuelta en `TorchConnector` (véase el [Tema 6](../Tema6/TorchConnectorHybridQNNs.md)), no se usa `to_dill()` sino el mecanismo nativo de PyTorch basado en `state_dict()`. Este enfoque guarda únicamente los tensores de pesos (clásicos y cuánticos) y desacopla por completo los pesos del backend de ejecución:

```python
import torch

# 1) Crear y entrenar el modelo híbrido
qnn = create_qnn()
model = Net(qnn)
# ... bucle de entrenamiento en PyTorch ...

# 2) Guardar el diccionario de pesos (y opcionalmente el estado del optimizador)
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
    },
    "checkpoint_hibrido.pt",
)

# 3) Reconstruir la arquitectura (incluso con otro simulador o QPU) y cargar pesos
new_qnn = create_qnn()
loaded_model = Net(new_qnn)
checkpoint = torch.load("checkpoint_hibrido.pt", weights_only=True)
loaded_model.load_state_dict(checkpoint["model_state_dict"])
```

### Comparativa rápida de persistencia

| Tipo de modelo | Guardado | Carga | Reanudación de entrenamiento |
| --- | --- | --- | --- |
| Algoritmos Qiskit ML (`VQC`, `VQR`, `NeuralNetworkClassifier`, `QSVC`) | `model.to_dill("ruta.model")` | `Clase.from_dill("ruta.model")` | `model.warm_start = True` + `.fit()` |
| Redes híbridas PyTorch + `TorchConnector` | `torch.save(model.state_dict(), "ruta.pt")` | `model.load_state_dict(torch.load("ruta.pt"))` | Guardar también `optimizer.state_dict()` y continuar el bucle |

### Referencias

* Documentación oficial: [Tutorial 09 - Saving, Loading Models and Continuous Training](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/09_saving_and_loading_models.html)
* PyTorch Docs: [Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
