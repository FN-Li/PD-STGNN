"""Define the shared interface for the GAT+LSTM forecasting model."""

import torch
import torch.nn as nn


class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, data):
        raise NotImplementedError("Subclasses must implement forward().")

    def predict(self, data):
        """Run inference without changing the training mode of the caller."""
        training = self.training
        try:
            self.eval()
            with torch.no_grad():
                return self.forward(data)
        finally:
            if training:
                self.train()
