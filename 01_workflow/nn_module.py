import torch
import torch.nn as nn
import pandas as pd
import numpy as np

"""
class Model(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.linear1 = nn.Linear(num_features, 3)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(3, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, features):
        out = self.linear1(features)
        out = self.relu(out)
        out = self.linear2(out)
        out = self.sigmoid(out)

        return out


features = torch.rand(10, 5)
print(features)

model = Model(features.shape[1])
print(model.linear1.weight)
print(model.linear1.bias)
print(model.linear2.weight)
print(model.linear2.bias)

from torchinfo import summary
print(summary(model, input_size=(10, 5)))"""

# Full Neural Network using Sequential Container

class Model(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(num_features, 3),
            nn.ReLU(),
            nn.Linear(3, 1),
            nn.Sigmoid()
        )

    def forward(self, features):
        out = self.network(features)
        return out

features = torch.rand(10, 5)
print(features)

model = Model(features.shape[1])
for name, parameter in model.named_parameters():
    print(f"{name}: {parameter}")


from torchinfo import summary
print(summary(model, input_size=(10, 5)))