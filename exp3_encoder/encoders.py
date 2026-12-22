"""Recipe encoders for the controlled comparison (copied from the direction-A grid script)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TFEnc(nn.Module):
    """direction A: op emb + positional emb + 1 Transformer layer, output mean ‖ last (2*dim)."""
    def __init__(self, dim: int = 64, length: int = 20) -> None:
        super().__init__()
        self.op = nn.Embedding(7, dim)
        self.pos = nn.Parameter(torch.randn(length, dim) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.0, batch_first=True), 1)
        self.out_dim = 2 * dim

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        h = self.tf(self.op(r) + self.pos)
        return torch.cat([h.mean(1), h[:, -1]], 1)


class MLPEnc(nn.Module):
    def __init__(self, dim: int = 64, length: int = 20) -> None:
        super().__init__()
        self.op = nn.Embedding(7, 8)
        self.net = nn.Sequential(nn.Linear(length * 8, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.out_dim = 64

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.net(self.op(r).flatten(1))


class CNNEnc(nn.Module):
    def __init__(self, dim: int = 64, length: int = 20) -> None:
        super().__init__()
        self.op = nn.Embedding(7, 3)
        L = length * 3
        self.convs = nn.ModuleList(nn.Conv1d(1, 1, k, stride=3) for k in (6, 9, 12))
        self.out_dim = sum(1 + (L - k) // 3 for k in (6, 9, 12))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        s = self.op(r).reshape(r.size(0), 1, -1)
        return torch.cat([c(s).flatten(1) for c in self.convs], 1)


class BagEnc(nn.Module):
    def __init__(self, dim: int = 64, length: int = 20) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.out_dim = 64

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        counts = F.one_hot(r, 7).sum(1).float() / r.size(1)
        return self.net(counts)


