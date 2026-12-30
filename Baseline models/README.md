# Baseline models

This directory contains the five models used to benchmark PD-STGNN for one-day-ahead streamflow forecasting. Each model has its own subdirectory. All five models share a single [requirements.txt](requirements.txt) file.

## 1. Long Short-Term Memory (LSTM)

LSTM learns temporal dependencies in streamflow and meteorological observations from all stations. It jointly forecasts streamflow at the six hydrological stations without explicitly modeling river network connectivity.

### Running the LSTM baseline

Copy the `data/processed/` folder from a graph-based baseline such as GCN to `LSTM/data/processed/`. No separate preprocessing is required.

Edit `config/default.yaml` as needed, set `PREDICT_ONLY = False` in `train_lstm.py`, and run the script from the LSTM directory.

## 2. Graph Convolutional Network (GCN)

GCN aggregates information from neighboring stations using fixed, degree-normalized weights. Each layer shares a single feature transformation matrix across all connections.

## 3. Edge-Conditioned Convolution (ECC)

ECC generates a feature transformation matrix for each edge using only the connection type and the scaled geographical distance between stations.

## 4. Graph Attention Network (GAT)

At each time step, GAT uses multi-head attention to compute aggregation weights from station features without using physical edge attributes. The prediction layer uses the station representations from the last day of the input window.

## 5. GAT+LSTM

GAT aggregates information from neighboring stations at each time step. An LSTM then learns temporal dependencies in the resulting sequence of features for each hydrological station.
