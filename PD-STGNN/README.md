# PD-STGNN

**A Physics-Informed Dynamic Spatiotemporal Graph Neural Network for Multi-Station Streamflow Forecasting**

PD-STGNN uses 15 days of streamflow and weather observations to forecast next-day streamflow at 6 stations simultaneously. The study covered 6 hydrological and 15 meteorological stations in the middle and lower reaches of the Weihe River Basin, China (1980–2024).

## How the model works

The [graph builder](dataset/graph_builder.py) defines connections between stations. The [dataset](dataset/runoff_dataset.py) groups daily observations into input windows. The [model](models/ecc_model.py) combines three components.

- **Physical edge attributes.** Physics-informed edge-conditioned convolution (Phy-ECC) generates a feature transformation matrix for each directed edge using attributes such as distance, elevation difference, and slope.
- **Dynamic information exchange.** The dynamic gated correction function (DGCF) adjusts each message independently using edge attributes and the current features of the source and target nodes. Each node sums all incoming messages, including its own.
- **Temporal memory.** A long short-term memory (LSTM) network processes each node's sequence. The prediction head uses the final hidden states of the hydrological nodes to forecast streamflow.

## Installation

The experiments used Python 3.11.9, PyTorch 2.7.1 (CUDA 11.8), and PyTorch Geometric 2.7.0.

Install the appropriate PyTorch 2.7.1 build for your hardware using the [official installation instructions](https://pytorch.org/get-started/previous-versions/). Then install the remaining dependencies listed in [requirements.txt](requirements.txt).

## Input data

The six CSV files in `data/raw/` contain station metadata, daily observations, and network topology.

Daily streamflow observations were obtained from the Hydrological Yearbook compiled by the Yellow River Conservancy Commission. Daily precipitation, air temperature, and relative humidity data were obtained from the China Surface Climate Daily Data Set (V3.0) provided by the [China Meteorological Administration](https://data.cma.cn/en). Access to both datasets is subject to the policies of their respective providers.

The complete daily streamflow and meteorological records for 1980–2024 are not included in this repository. Five days of observations are provided as examples to illustrate the required input data format. Users should obtain the original observations from the respective data providers and organize them according to the same format before preprocessing.

## Usage

Run the scripts from the project root. Model and training settings are defined in `config/default.yaml`.

### 1. Data preprocessing

Run `prepare_data.py` to save the processed data in `data/processed/`. If the inputs change, rename this directory first to prevent reuse of cached data.

Missing inputs are imputed using preceding and subsequent observations before data splitting.

### 2. Hyperparameter optimization (optional)

Run `tune.py` to optimize hyperparameters with Optuna. Copy the selected settings from `config/best_config_optuna.yaml` to `config/default.yaml` before training.

### 3. Model training and evaluation

Run `main.py` to train and evaluate PD-STGNN. The script saves the selected model in `checkpoints/` and the evaluation results in `results/`.

## Output files

- `checkpoints/ecc_runoff_best_*.pth` stores the selected model weights and configuration.
- `results/test_results_<timestamp>.xlsx` contains predicted and observed streamflow for each hydrological station.
- `results/test_results_*_flow_metrics.xlsx` contains RMSE values for low, medium, and high flows.
- `results/training_efficiency/` contains performance metrics and timing data for each epoch.
- `results/*_gradients_*/` contains gradient RMS statistics and metadata when gradient recording is enabled.
- `results/debug_edge_table.csv` lists directed edges and their attributes.
- `results/Analysis/1.DGCF_Gate.xlsx` contains first-layer gating coefficients for each edge on selected input dates (2024 by default).
- `results/Analysis/2.Pure_ECC_Matrix_Frobenius_Energy.xlsx` contains the squared Frobenius norm of each first-layer edge transformation matrix before gating.

**Forecast dates.** The `Date` column marks the last input day. With consecutive daily records and the default one-day lead time, both predicted and observed streamflow refer to the following day.
