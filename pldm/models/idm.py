import math

import torch
from torch import nn


class InverseDynamicsModel(nn.Module):
    """Infer a low-level latent action from consecutive latent patch states."""

    def __init__(self, latent_dim: int, hidden_dim: int = 512, num_heads: int = 1):
        super().__init__()
        self.latent_dim = latent_dim
        if latent_dim % num_heads != 0:
            num_heads = 1
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads

        self.W_Q = nn.Linear(latent_dim, latent_dim)
        self.W_K = nn.Linear(latent_dim, latent_dim)
        self.W_V = nn.Linear(latent_dim, latent_dim)

        self.mlp = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_t: Tensor of shape (B, P, d).
            z_next: Tensor of shape (B, P, d).

        Returns:
            Tensor of shape (B, d), the inferred low-level latent action.
        """
        if z_t.ndim != 3 or z_next.ndim != 3:
            raise ValueError(
                "InverseDynamicsModel expects z_t and z_next with shape (B, P, d)"
            )
        if z_t.shape != z_next.shape:
            raise ValueError(
                f"z_t and z_next must have the same shape, got "
                f"{tuple(z_t.shape)} and {tuple(z_next.shape)}"
            )
        if z_t.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension {self.latent_dim}, got {z_t.shape[-1]}"
            )

        q = self.W_Q(z_t)
        k = self.W_K(z_next)
        v = self.W_V(z_next)

        if self.num_heads > 1:
            batch_size, patches, _ = q.shape
            q = q.view(batch_size, patches, self.num_heads, self.head_dim).transpose(
                1, 2
            )
            k = k.view(batch_size, patches, self.num_heads, self.head_dim).transpose(
                1, 2
            )
            v = v.view(batch_size, patches, self.num_heads, self.head_dim).transpose(
                1, 2
            )
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v)
            attn_out = attn_out.transpose(1, 2).reshape(
                batch_size, patches, self.latent_dim
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.latent_dim)
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v)

        pooled = attn_out.mean(dim=1)
        return self.mlp(pooled)
