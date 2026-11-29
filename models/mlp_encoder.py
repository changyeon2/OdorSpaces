import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, dim, hidden_ratio=1.5):
        super().__init__()

        hidden = int(dim * hidden_ratio)

        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, dim)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.norm(x)
        h = self.act(self.fc1(h))
        h = self.act(self.fc2(h))
        h = self.fc3(h)
        return x + h
