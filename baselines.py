"""Comparison encoders: MLP, token-wise ablation, SurvTRACE and CoFormerSurv."""

import torch
import torch.nn.functional as F
from torch import nn

from transurv import TranSurv


def mlp(d_in, d_out=1, width=64, depth=2, dropout=0.1):
    """DeepSurv/DeepHit network (pycox MLPVanilla ordering: linear, ReLU, batch norm, dropout)."""
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(d_in, width), nn.ReLU(), nn.BatchNorm1d(width), nn.Dropout(dropout)]
        d_in = width
    return nn.Sequential(*layers, nn.Linear(d_in, d_out, bias=False))


class NoMix(TranSurv):
    """Feature tokens that attend only to themselves: the score is additive over covariates."""

    def forward(self, x):
        eye = torch.eye(self.in_features, dtype=torch.bool, device=x.device)
        return super().forward(x, mask=~eye)


class SurvTRACE(nn.Module):
    """Single-event SurvTRACE (Wang and Sun, 2022): scaled feature embeddings, BERT encoder,
    flattened head and piecewise-constant hazards on quantile intervals."""

    def __init__(self, d_in, n_out, hidden=16, layers=3, heads=2, inter=64, dropout=0.1):
        super().__init__()
        self.embed = nn.Parameter(1e-3 * torch.randn(d_in, hidden))
        block = nn.TransformerEncoderLayer(hidden, heads, inter, dropout, activation="gelu",
                                           layer_norm_eps=1e-12, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(d_in * hidden, inter), nn.ReLU(),
                                  nn.BatchNorm1d(inter), nn.Linear(inter, n_out))

    def forward(self, x):
        return self.head(self.encoder(x.unsqueeze(-1) * self.embed))


class CoFormerSurv(nn.Module):
    """CoFormerSurv (Wen and Li, 2026) for one data modality: encoder, inter-sample graph attention
    on a k-nearest-neighbour graph of all subjects (transductive) and a Cox head.
    With a single modality its inter-omics attention has one token and is omitted."""

    def __init__(self, d_in, hidden=100, k=9):
        super().__init__()
        self.k = k
        self.encoder = nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.Tanh())
        self.query = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.Linear(hidden, 30, bias=False), nn.ReLU(),
                                  nn.Linear(30, 1, bias=False))

    @torch.no_grad()
    def set_graph(self, x):
        d2 = torch.cdist(x, x).pow(2)
        w = torch.exp(-d2 / (0.3 * d2.median())) + torch.eye(len(x), device=x.device)
        knn = torch.zeros_like(w).scatter_(1, w.topk(self.k, 1).indices, 1.0)
        dinv = w.sum(1).rsqrt()
        self.log_graph = torch.log(dinv[:, None] * w * dinv[None, :] * knn)

    def forward(self, x):
        f = self.encoder(x)
        q = self.query(f)
        attn = torch.softmax(q @ q.T / q.shape[1] ** 0.5 + self.log_graph, dim=1)
        return self.head(attn @ F.normalize(self.value(f), dim=1))
