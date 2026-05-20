import torch
from torch import nn


class QueryGenerator(nn.Module):
    """Generate context-dependent high-level segmentation queries."""

    def __init__(self, latent_dim: int, num_queries: int = 4, hidden_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_queries = num_queries

        self.mlp = nn.Sequential(
            nn.LayerNorm(2 * latent_dim),
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_queries * latent_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_t: Tensor of shape (B, d) or patch tensor (B, P, d).
            z_next: Tensor of shape (B, d) or patch tensor (B, P, d).

        Returns:
            Tensor of shape (B, H, d).
        """
        if z_t.ndim == 3:
            z_t = z_t.mean(dim=1)
        if z_next.ndim == 3:
            z_next = z_next.mean(dim=1)
        if z_t.ndim != 2 or z_next.ndim != 2:
            raise ValueError("QueryGenerator expects inputs with shape (B, d)")
        if z_t.shape != z_next.shape:
            raise ValueError(
                f"z_t and z_next must have the same shape, got "
                f"{tuple(z_t.shape)} and {tuple(z_next.shape)}"
            )
        if z_t.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension {self.latent_dim}, got {z_t.shape[-1]}"
            )

        x = torch.cat([z_t, z_next], dim=-1)
        q = self.mlp(x)
        return q.reshape(z_t.shape[0], self.num_queries, self.latent_dim)
