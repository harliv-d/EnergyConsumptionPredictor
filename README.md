# EnergyConsumptionPredictor
A neural network that predicts energy demand from National Grid.
To use, download Alberto Vidal's dataset here: https://www.kaggle.com/datasets/albertovidalrod/electricity-consumption-uk-20092022?resource=download


# System Intent & Philosophy
I developed this neural network as I was fascinated by the varying demands in energy and how predictable they could be, when one does and does not take black swan events into account. This architecture is designed as a predictive tool to optimize resource distribution and provide data-driven forecasting to support sustainable energy campaigns and public sector infrastructure management.

# System Architecture & Topology

The model utilizes a deep Multi-Layer Perceptron (MLP) architecture built in PyTorch to process temporal sequences. 

- Input Layer: Dynamic sliding window mapping a rolling 24-hour cycle.
- Hidden Layers: Progressive feature-tapering bottlenecks to compress features without catastrophic loss.
- Activation Function: Rectified Linear Unit (ReLU) applied at each hidden layer to introduce non-linearity.
- Loss Function & Optimizer: Mean Squared Error (MSE) minimized via the Adam optimizer

# Dataset & Setup

The model trains on the comprehensive **Electricity Consumption UK (2009–2024)** dataset compiled by Alberto Vidal.

1. **Download the Data:** Access the raw annual CSV files on [Kaggle](https://www.kaggle.com/datasets/albertovidalrod/electricity-consumption-uk-20092022).
2. **Directory Structure:** Create an `electricity_data/` folder in the root directory of this project and extract all 18 annual CSV files into it:
While this neural network achieves precise convergence on historical baselines, relying entirely on stochastic deep learning models introduces systemic risks (e.g., algorithmic hallucinations or data manipulation). In a high-stakes civic deployment, this AI layer requires a secondary verification layer to cryptographically sign and lock input datasets—safeguarding infrastructure against malicious actors.
