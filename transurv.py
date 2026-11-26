"""Feature-token Transformer for a scalar Cox log-risk."""

import math

import torch
from torch import nn


class TranSurv(nn.Module):
    """Map a batch of numeric covariate vectors to log-risks of shape (batch, out_features).

    The input columns must follow the same feature order at fitting and prediction.
    Each subject is a separate sequence, with one learned token per column.
    ``out_features > 1`` is only used for the discrete-time ablation.
    """

    def __init__(
        self,
        in_features: int,
        d_model: int = 64,
        nhead: int = 2,
        dim_feedforward: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        out_features: int = 1,
    ):
        super().__init__()
        if min(in_features, d_model, nhead, dim_feedforward, num_layers, out_features) < 1:
            raise ValueError("Feature count, widths, head count and depth must be positive.")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead.")

        self.in_features = in_features
        self.feature_weight = nn.Parameter(torch.empty(in_features, d_model))
        self.feature_bias = nn.Parameter(torch.empty(in_features, d_model))
        radius = 1 / math.sqrt(d_model)
        nn.init.uniform_(self.feature_weight, -radius, radius)
        nn.init.uniform_(self.feature_bias, -radius, radius)

        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(num_layers)
        )
        self.readout = nn.Linear(d_model, out_features, bias=False)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"Expected a (batch, {self.in_features}) covariate tensor.")
        return x.unsqueeze(-1) * self.feature_weight + self.feature_bias

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        tokens = self.tokens(x)
        for layer in self.layers:
            tokens = layer(tokens, src_mask=mask)
        return self.readout(tokens.mean(dim=1))

    @torch.no_grad()
    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """Attention weights of the first block, shape (batch, heads, features, features)."""
        z = self.tokens(x)
        return self.layers[0].self_attn(z, z, z, need_weights=True, average_attn_weights=False)[1]

    @torch.no_grad()
    def interaction_map(self):
        """sum_a |A_a| for the first block, with A_a = E W_Q^(a) W_K^(a)T E^T / sqrt(d_k) the coefficients of
        x_i x_j in the attention log-odds of head a; symmetrized, zero diagonal, scaled to maximum one."""
        attn = self.layers[0].self_attn
        d, heads = self.feature_weight.shape[1], attn.num_heads
        dk = d // heads
        q = self.feature_weight @ attn.in_proj_weight[:d].T
        k = self.feature_weight @ attn.in_proj_weight[d:2 * d].T
        a = sum((q[:, s] @ k[:, s].T).abs() for s in (slice(h * dk, (h + 1) * dk) for h in range(heads))) / math.sqrt(dk)
        a = (a + a.T) / 2
        a.fill_diagonal_(0)
        return (a / a.max()).cpu().numpy()
