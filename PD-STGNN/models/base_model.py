import torch.nn as nn

class BaseModel(nn.Module):
    """
    Base class for streamflow forecasting models.
    """

    def __init__(self):
        super().__init__()
    
    def forward(self, data):
        raise NotImplementedError("Subclasses must implement the forward method.")