# Qiskit-Machine-Learning

Apuntes en español de todos los tutoriales oficiales de [`qiskit-machine-learning`](https://qiskit-community.github.io/qiskit-machine-learning/), actualizados a **Qiskit 2.x** y **Qiskit Machine Learning 0.9.x** (Primitives V2: `StatevectorEstimator` y `StatevectorSampler`).

## Temario

1. [Quantum Neural Networks (QNN)](Tema1/QuantumNeuralNetworks.md)
2. [Neural Network Classifier & Regressor](Tema2/NeuralNetworkClassifierRegressor.md)
3. [Training a Quantum Model on a Real Dataset](Tema3/TrainingQuantumModelRealDataset.md)
4. [Quantum Kernel Machine Learning](Tema4/QuantumKernelMachineLearning.md)
5. [PyTorch qGAN Implementation](Tema5/PyTorchQGAN.md)
6. [Torch Connector and Hybrid QNNs](Tema6/TorchConnectorHybridQNNs.md)
7. [Pegasos Quantum Support Vector Classifier](Tema7/PegasosQSVC.md)
8. [Quantum Kernel Training for Machine Learning Applications](Tema8/QuantumKernelTraining.md)
9. [Saving, Loading Qiskit Machine Learning Models and Continuous Training](Tema9/SavingLoadingModels.md)
10. [Effective Dimension of Qiskit Neural Networks](Tema10/EffectiveDimension.md)
11. [The Quantum Convolutional Neural Network (QCNN)](Tema11/QCNN.md)
12. [The Quantum Autoencoder (QAE)](Tema12/QuantumAutoencoder.md)
13. [Quantum Bayesian Inference (QBI)](Tema13/QuantumBayesianInference.md) *(tutorial añadido en v0.9)*

## Requisitos de entorno

```bash
pip install qiskit qiskit-machine-learning scikit-learn matplotlib seaborn pandas scipy torch torchvision
```

## Estructura del repositorio

* `Tema1/` a `Tema13/`: apuntes completos en Markdown con fundamentos matemáticos, diagramas y código Python comentado.
* `Tema11/`: incluye además los notebooks [QCNN.ipynb](Tema11/QCNN.ipynb), [QCNN_bees_ants.ipynb](Tema11/QCNN_bees_ants.ipynb) y los pesos iniciales [11_qcnn_initial_point.json](Tema11/11_qcnn_initial_point.json).
* `Tema12/`: incluye los pesos iniciales [12_qae_initial_point.json](Tema12/12_qae_initial_point.json) para el autoencoder de dígitos.
