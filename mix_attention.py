"""Single-stage Mix-Attention adapter for DDRNet's final fusion."""

import torch
from torch import nn
from torch.nn import functional as F


class LightMixAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.key_grid = 7
        self.heads = 2
        self.head_dim = 16
        dim = self.heads * self.head_dim

        self.query = nn.Linear(128, dim, bias=False)
        self.query_norm = nn.LayerNorm(dim)
        self.low_projection = nn.Conv2d(256, dim, kernel_size=1, bias=False)
        self.sppm_projection = nn.Conv2d(128, dim, kernel_size=1, bias=False)
        self.context_norm = nn.LayerNorm(2 * dim)
        self.key_value = nn.Linear(2 * dim, 2 * dim, bias=False)
        self.output = nn.Linear(dim, 128, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.01))

    def split_heads(self, tokens):
        return tokens.reshape(tokens.shape[0], tokens.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, high, low, context):
        high_tokens = high.flatten(2).transpose(1, 2)
        query = self.split_heads(self.query_norm(self.query(high_tokens)))

        grid = tuple(min(self.key_grid, size) for size in context.shape[-2:])
        low = self.low_projection(F.adaptive_avg_pool2d(low, grid))
        context = self.sppm_projection(F.adaptive_avg_pool2d(context, grid))
        mixed = torch.cat((low, context), dim=1).flatten(2).transpose(1, 2)
        key, value = self.key_value(self.context_norm(mixed)).chunk(2, dim=-1)
        key, value = self.split_heads(key), self.split_heads(value)
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        attended = attended.transpose(1, 2).flatten(2)
        residual = self.output(attended).transpose(1, 2).reshape_as(high)
        return residual * self.residual_scale.to(dtype=residual.dtype)
