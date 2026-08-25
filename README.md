# Federated Learning with Differential Privacy

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

A from-scratch implementation of a Federated Learning system in Python built without high-level deep learning frameworks so that the core mechanics (model training, FedAvg aggregation, and differential privacy) are fully transparent and inspectable, not hidden behind library abstractions.

The system simulates multiple clients collaboratively training a shared neural network **without ever sharing raw data** - only model updates are communicated, and those updates are further protected with differential privacy before aggregation.

-------

## Table of Contents
- [Why This Project](#why-this-project)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [How Federated Learning Works](#how-federated-learning-works)
- [Project Structure](#project-structure)
- [Core Components](#core-components)
- [Getting Started](#getting-started)
- [Experiments](#experiments)
- [Results](#results)
- [Key Takeaways](#key-takeaways)
- [Future Improvements](#future-improvements)
- [License](#license)

-------

## Why This Project

Most federated learning tutorials lean entirely on PyTorch/TensorFlow, which makes the underlying algorithm hard to see. This project implements the neural network, gradient descent, FedAvg aggregation, and the differential privacy mechanism manually, in order to understand — and be able to explain — exactly what's happening at each step of a federated training round.

-------

## Features

- Neural network implemented from scratch (forward pass, backpropagation, gradient descent)
- Federated Averaging (FedAvg) for multi-client model aggregation
- Differential privacy applied to client updates before aggregation
- Non-IID data partitioning across clients
- Side-by-side comparison: Federated Learning vs. Centralized Learning
- Six+ structured experiments analyzing different federated learning settings
- Result visualization (accuracy curves, privacy-vs-accuracy trade-off plots)

-------

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Numerical computing | NumPy |
| ML utilities | scikit-learn |
| Visualization | Matplotlib, Seaborn |

-------

## How Federated Learning Works

In centralized machine learning, all training data is collected on one server before training begins. Federated learning inverts this: **the data never leaves the client.**

```
1. Server initializes a global model
2. Global model is sent to all clients
3. Each client trains locally on its own private data
4. Clients send back only their updated model weights (not their data)
5. Server aggregates updates via Federated Averaging (FedAvg)
6. Differential privacy noise is applied to protect individual client contributions
7. Updated global model is redistributed
8. Steps 3–7 repeat for multiple communication rounds
```

-------

## Project Structure

```
federated-learning-project/
├── federated_learning_project.py   # Core simulation: model, clients, server, FedAvg
├── experiments.py                  # Experiment suite + result plotting
├── assets/                         # Result graphs (see Results section below)
├── FEDERATED_LEARNING_GUIDE.md     # Deeper conceptual walkthrough
├── requirements.txt
└── README.md
```
-------

## Core Components

**Neural Network** — implemented from scratch: forward propagation, backpropagation, gradient descent, weight updates.

**Federated Client** — holds a private local dataset, trains the model locally, and communicates only updated weights (never raw data) back to the server.

**Federated Server** — registers clients, distributes the global model, collects client updates, performs FedAvg aggregation, applies differential privacy, and evaluates the resulting global model each round.
-------

## Getting Started

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the main simulation
```bash
python federated_learning_project.py
```

### Run the full experiment suite
```bash
python experiments.py
```

-------

## Experiments

| Experiment | What it measures |
|---|---|
| Number of clients | How aggregation quality scales with more participants |
| Privacy vs. accuracy | Trade-off between differential privacy noise level and model accuracy |
| Local epochs | Effect of local training depth per communication round |
| IID vs. Non-IID | Performance gap between balanced and skewed client data distributions |
| Healthcare simulation | A realistic scenario where data-sharing constraints matter most |
| Scalability analysis | System behavior as client count grows |

Each experiment produces a corresponding plot in `assets/` for visual comparison.

-------

## Results

**At a glance:**

| Setting | Global Accuracy |
|---|---|
| Centralized (no privacy) | *99.12%* |
| Federated, IID data | *98.25%* |
| Federated, Non-IID data | *98.25%* |
| Federated + Differential Privacy | 75.44%+ |


>
> ![Privacy vs Accuracy](assets/exp2_privacy_levels.png)
> ![IID vs Non-IID Comparison](assets/exp4_iid_vs_noniid.png)
> ![Client Scalability](assets/exp6_scalability.png)

**Sample training output:**
```
Round 1
Client-1 Accuracy : 0.82
Client-2 Accuracy : 0.79
Client-3 Accuracy : 0.84
Client-4 Accuracy : 0.80
Global Accuracy   : 0.83
```

-------

## Key Takeaways

Building this project deepened my understanding of:

- Federated learning protocols and communication rounds
- Neural networks and gradient-based optimization, implemented from first principles
- Model aggregation strategies (FedAvg)
- Differential privacy as a formal, quantifiable privacy guarantee
- The accuracy/privacy trade-off under non-IID data
- Designing and running controlled ML experiments

-------

## Future Improvements

- [ ] Secure aggregation (cryptographic protection of individual updates)
- [ ] Byzantine fault tolerance (robustness to malicious/faulty clients)
- [ ] Gradient compression for communication efficiency
- [ ] Asynchronous federated learning
- [ ] Scaling to larger, real-world datasets
- [ ] Deep learning variants using PyTorch/TensorFlow

-------

## License

MIT - feel free to use, adapt, and build on this.
