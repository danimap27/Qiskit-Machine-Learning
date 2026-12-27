# Tema 13: Inferencia Bayesiana Cuántica (Quantum Bayesian Inference)

[Anterior: Tema 12 - The Quantum Autoencoder](../Tema12/QuantumAutoencoder.md) | [Volver al índice](../README.md)

Este tema adicional cubre el tutorial incorporado en `qiskit-machine-learning` 0.9 sobre **Inferencia Bayesiana Cuántica (QBI)** mediante la clase `QBayesian`. Se muestra cómo traducir una red bayesiana clásica (nodos y tablas de probabilidad condicional) a un circuito cuántico de preparación de estados y cómo aplicar **muestreo por rechazo cuántico** con amplificación de amplitud de Grover para estimar probabilidades condicionales $P(Q \,|\, E)$ con ventaja cuadrática respecto al muestreo clásico.

## Índice

1. [Inferencia Bayesiana clásica vs cuántica](#1-inferencia-bayesiana-clásica-vs-cuántica)
2. [Codificación de probabilidades condicionales con rotaciones $R_y$](#2-codificación-de-probabilidades-condicionales-con-rotaciones-r_y)
   1. [Ejemplo 1: Red Bayesiana de dos nodos](#21-ejemplo-1-red-bayesiana-de-dos-nodos)
   2. [Ejemplo 2: Red Burglary Alarm (5 nodos)](#22-ejemplo-2-red-burglary-alarm-5-nodos)
3. [Muestreo por rechazo cuántico (`rejection_sampling`)](#3-muestreo-por-rechazo-cuántico-rejection_sampling)
4. [Inferencia condicional (`inference`)](#4-inferencia-condicional-inference)
5. [Resumen y referencias](#5-resumen-y-referencias)

---

## 1. Inferencia Bayesiana clásica vs cuántica

Una **red bayesiana** es un grafo acíclico dirigido (DAG) donde cada nodo representa una variable aleatoria y las aristas representan dependencias condicionales cuantificadas mediante tablas de probabilidad condicional (CPT).

La inferencia exacta en redes bayesianas generales es un problema **#P-hard**. Por ello se recurre habitualmente a métodos aproximados como el muestreo por rechazo (*rejection sampling*): se generan muestras de la distribución conjunta y se conservan únicamente las compatibles con la evidencia observada $e$. Cuando la probabilidad de la evidencia $P(e)$ es muy pequeña, el muestreo clásico necesita $\mathcal{O}\big(n m \, P(e)^{-1}\big)$ operaciones por muestra válida (donde $n$ es el número de nodos y $m$ el número máximo de padres por nodo).

El algoritmo de Low, Yoder y Chuang (2014), implementado en `QBayesian`, codifica la red bayesiana como un circuito cuántico unitario y aplica **amplificación de amplitud** (generalización del algoritmo de Grover) sobre el subespacio que satisface la evidencia $e$. Esto reduce la complejidad por muestra a una ganancia cuadrática en la probabilidad de la evidencia:

$$\mathcal{O}\!\left(n m \, P(e)^{-1}\right) \,\longrightarrow\, \mathcal{O}\!\left(n \, 2^m \, P(e)^{-1/2}\right)$$

En `qiskit-machine-learning`, `QBayesian` recibe el circuito de la red bayesiana (donde el nombre de cada `QuantumRegister` identifica la variable aleatoria) y una primitiva `BaseSamplerV2` (`StatevectorSampler` por defecto).

---

## 2. Codificación de probabilidades condicionales con rotaciones $R_y$

Aplicar una rotación $R_y(\theta)$ al estado $|0\rangle$ prepara la superposición:

$$R_y(\theta)|0\rangle = \cos\!\left(\frac{\theta}{2}\right)|0\rangle + \sin\!\left(\frac{\theta}{2}\right)|1\rangle$$

Por tanto, la probabilidad de medir $|1\rangle$ vale $p = \sin^2(\theta / 2)$ y la de medir $|0\rangle$ vale $1 - p = \cos^2(\theta / 2)$. Despejando $\theta$ obtenemos la regla de codificación para cualquier probabilidad $p \in [0, 1]$:

$$\theta = 2 \arcsin\!\left(\sqrt{p}\right)$$

Para codificar probabilidades condicionales $P(Y=1 \,|\, X)$ empleamos rotaciones controladas `cry` (o multicontroladas `mcry` cuando un nodo tiene varios padres):

* Condición $X = 1$: puerta `cry(theta_Y_X, control=X, target=Y)`.
* Condición $X = 0$: rodear la puerta controlada con puertas `X` sobre el qubit de control (`x(X)` $\to$ `cry(theta_Y_nX, X, Y)` $\to$ `x(X)`).

### 2.1. Ejemplo 1: Red Bayesiana de dos nodos

Consideramos la red $X \to Y$ con $P(X=1) = 0.2$, $P(Y=1 \,|\, X=1) = 0.9$ y $P(Y=1 \,|\, X=0) = 0.3$:

<div align="center">
<img src="images/Two_Node_Bayesian_Network.png" width="60%" alt="Figura 1: Red bayesiana de dos nodos">
</div>

*Figura 1. Red bayesiana de dos nodos $X \to Y$ con sus tablas de probabilidad condicional.*

```python
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister

# Ángulos de rotación correspondientes a la CPT
theta_X = 2 * np.arcsin(np.sqrt(0.2))
theta_Y_X = 2 * np.arcsin(np.sqrt(0.9))
theta_Y_nX = 2 * np.arcsin(np.sqrt(0.3))

# Cada variable requiere un QuantumRegister con nombre (usado por QBayesian)
qrX = QuantumRegister(1, name="X")
qrY = QuantumRegister(1, name="Y")
qc_2n = QuantumCircuit(qrX, qrY, name="Bayes net small")

# P(X)
qc_2n.ry(theta_X, qrX)
# P(Y | X = 1)
qc_2n.cry(theta_Y_X, control_qubit=qrX, target_qubit=qrY)
# P(Y | X = 0)
qc_2n.x(qrX)
qc_2n.cry(theta_Y_nX, control_qubit=qrX, target_qubit=qrY)
qc_2n.x(qrX)

qc_2n.draw("mpl", style="bw", plot_barriers=False, justify="none", fold=-1)
```

### 2.2. Ejemplo 2: Red Burglary Alarm (5 nodos)

Modelamos el clásico ejemplo de alarma doméstica con 5 variables binarias: Robo (`B`), Terremoto (`E`), Alarma (`A`), Llamada de John (`J`) y Llamada de Mary (`M`), cuyas probabilidades condicionales aparecen en la Figura 2.

<div align="center">
<img src="images/Burglary_Alarm.png" width="80%" alt="Figura 2: Red bayesiana Burglary Alarm">
</div>

*Figura 2. Red bayesiana de 5 nodos Burglary Alarm con sus tablas de probabilidad condicional.*

```python
# Ángulos de rotación de las tablas CPT de la Figura 2
theta_B = 2 * np.arcsin(np.sqrt(0.001))
theta_E = 2 * np.arcsin(np.sqrt(0.002))

theta_A_BE = 2 * np.arcsin(np.sqrt(0.95))    # P(A | B=1, E=1)
theta_A_BnE = 2 * np.arcsin(np.sqrt(0.94))   # P(A | B=1, E=0)
theta_A_nBE = 2 * np.arcsin(np.sqrt(0.29))   # P(A | B=0, E=1)
theta_A_nBnE = 2 * np.arcsin(np.sqrt(0.001)) # P(A | B=0, E=0)

theta_J_A = 2 * np.arcsin(np.sqrt(0.9))      # P(J | A=1)
theta_J_nA = 2 * np.arcsin(np.sqrt(0.05))    # P(J | A=0)
theta_M_A = 2 * np.arcsin(np.sqrt(0.3))      # P(M | A=1)
theta_M_nA = 2 * np.arcsin(np.sqrt(0.9))     # P(M | A=0)

# Un QuantumRegister por variable
var = ["B", "E", "A", "J", "M"]
qr = [QuantumRegister(1, name=v) for v in var]
qc_ba = QuantumCircuit(*qr, name="Burglary Alarm")

# Nodos raíz: P(B) y P(E)
qc_ba.ry(theta_B, qr[0])
qc_ba.ry(theta_E, qr[1])

# P(A | B=1, E=1)
qc_ba.mcry(theta_A_BE, [qr[0][0], qr[1][0]], qr[2][0])

# P(A | B=0, E=1)
qc_ba.x(qr[0])
qc_ba.mcry(theta_A_nBE, [qr[0][0], qr[1][0]], qr[2][0])
qc_ba.x(qr[0])

# P(A | B=1, E=0)
qc_ba.x(qr[1])
qc_ba.mcry(theta_A_BnE, [qr[0][0], qr[1][0]], qr[2][0])
qc_ba.x(qr[1])

# P(A | B=0, E=0)
qc_ba.x(qr[0])
qc_ba.x(qr[1])
qc_ba.mcry(theta_A_nBnE, [qr[0][0], qr[1][0]], qr[2][0])
qc_ba.x(qr[0])
qc_ba.x(qr[1])

# Hijos de A: P(J | A=1) y P(M | A=1)
qc_ba.cry(theta_J_A, qr[2], qr[3])
qc_ba.cry(theta_M_A, qr[2], qr[4])

# Hijos de A: P(J | A=0) y P(M | A=0)
qc_ba.x(qr[2])
qc_ba.cry(theta_J_nA, qr[2], qr[3])
qc_ba.cry(theta_M_nA, qr[2], qr[4])
qc_ba.x(qr[2])

qc_ba.draw("mpl", style="bw", plot_barriers=False, justify="none", fold=-1)
```

> **Nota sobre el notebook oficial:** el tutorial original de Qiskit contiene un error tipográfico en las líneas de `A` (usaba `theta_E` en lugar de `theta_A_BE` e intercambiaba `theta_A_BnE` con `theta_A_nBE`). El código anterior ya corrige esa correspondencia para respetar exactamente la CPT de la Figura 2.

---

## 3. Muestreo por rechazo cuántico (`rejection_sampling`)

Instanciamos `QBayesian` con el circuito y `StatevectorSampler`. El método `rejection_sampling(evidence=...)` amplifica las amplitudes compatibles con la evidencia hasta superar el umbral de aceptación `threshold` (por ejemplo, `0.97` exige que cada qubit de evidencia tome el valor observado al menos el 97% de las veces).

```python
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit.visualization import plot_histogram
from qiskit_machine_learning.algorithms import QBayesian

sampler = Sampler()

# 1) Red de 2 nodos condicionada a X = 1
qb_2n = QBayesian(circuit=qc_2n, sampler=sampler)
evidence = {"X": 1}

# Ajustar umbral de aceptación y devolver diccionario formateado con etiquetas legibles
qb_2n.threshold = 0.97
samples = qb_2n.rejection_sampling(evidence=evidence, format_res=True)
print(samples)
# Salida esperada: {'P(Y=0|X=1)': ~0.100, 'P(Y=1|X=1)': ~0.900}

# 2) Distribución conjunta completa de Burglary Alarm (evidencia vacía)
qb_ba = QBayesian(circuit=qc_ba, sampler=sampler)
counts = qb_ba.rejection_sampling(evidence={})
plot_histogram({k: v for k, v in counts.items() if v > 0.0001})
```

---

## 4. Inferencia condicional (`inference`)

El método `inference(query=..., evidence=...)` calcula directamente la probabilidad posterior $P(\text{query} \,|\, \text{evidence})$ a partir del muestreo por rechazo cuántico:

```python
# Ejemplo 1: calcular P(Y = 0 | X = 1) en la red de 2 nodos (valor teórico exacto: 0.10)
p_y0_given_x1 = qb_2n.inference(query={"Y": 0}, evidence={"X": 1})
print(f"P(Y=0 | X=1) = {p_y0_given_x1:.6f}")

# Ejemplo 2: probabilidad de robo sabiendo que John ha llamado, P(B = 1 | J = 1)
qb_ba.threshold = 0.97
p_b1_given_j1 = qb_ba.inference(query={"B": 1}, evidence={"J": 1})
print(f"P(B=1 | J=1) = {p_b1_given_j1:.6f}")
print("¿Convergió la amplificación de amplitud?:", qb_ba.converged)
```

En la red *Burglary Alarm* con las tablas exactas de la Figura 2, el valor teórico de $P(B=1 \,|\, J=1)$ es aproximadamente `0.0163` (mediante regla de Bayes exacta: $P(J=1, B=1) \approx 0.000849$ frente a $P(J=1) \approx 0.05214$). Comprobar `qb_ba.converged` permite verificar si la amplificación de amplitud alcanzó el umbral fijado dentro del número máximo de iteraciones.

---

## 5. Resumen y referencias

* Cada nodo de la red bayesiana se codifica en un `QuantumRegister` individual con nombre propio, usando rotaciones $R_y(2\arcsin\sqrt{p})$ y sus versiones controladas (`cry`, `mcry`).
* `QBayesian` automatiza el oráculo de evidencia y la amplificación de amplitud de Grover mediante `rejection_sampling` e `inference`.
* El parámetro `threshold` controla el compromiso entre precisión de la postselección y profundidad del circuito de amplificación.

### Referencias

* Low, G. H., Yoder, T. J., & Chuang, I. L. (2014). *Quantum inference on Bayesian networks*. Physical Review A, 89(6), 062315. [arXiv:1402.7359](https://arxiv.org/abs/1402.7359)
* Documentación oficial: [Tutorial 13 - Quantum Bayesian Inference](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/13_quantum_bayesian_inference.html)
