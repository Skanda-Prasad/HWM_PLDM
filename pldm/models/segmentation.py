import math
from typing import List

import torch
from torch import nn


class SoftSegmentation(nn.Module):
    """Softly segment low-level latent actions into high-level latent actions."""

    def __init__(self, tau: float = 1.0, eps: float = 0.3):
        super().__init__()
        self.tau = tau
        self.eps = eps

    def forward(
        self,
        Q: torch.Tensor,
        A_low: torch.Tensor,
        tau: float = None,
        eps: float = None,
    ):
        """
        Args:
            Q: Query matrix of shape (B, H, d).
            A_low: Low-level latent action sequence of shape (B, K, d).
            tau: Optional temperature override for gates.
            eps: Optional active-query threshold override. Kept for API symmetry.

        Returns:
            a_high_gated, gates, alpha, mu, spread.
        """
        del eps
        tau = self.tau if tau is None else tau

        if Q.ndim != 3 or A_low.ndim != 3:
            raise ValueError("SoftSegmentation expects Q=(B,H,d), A_low=(B,K,d)")
        if Q.shape[0] != A_low.shape[0] or Q.shape[-1] != A_low.shape[-1]:
            raise ValueError(
                f"Incompatible Q and A_low shapes: {tuple(Q.shape)}, "
                f"{tuple(A_low.shape)}"
            )

        latent_dim = Q.shape[-1]
        scores = torch.einsum("bhd,bkd->bhk", Q, A_low) / math.sqrt(latent_dim)
        alpha = torch.softmax(scores, dim=-1)

        K = A_low.shape[1]
        positions = torch.arange(K, device=A_low.device, dtype=A_low.dtype)
        mu = (alpha * positions).sum(dim=-1)
        spread = ((positions.view(1, 1, K) - mu.unsqueeze(-1)) ** 2 * alpha).sum(dim=-1)
        gates = torch.exp(-spread / tau)

        a_high = torch.einsum("bhk,bkd->bhd", alpha, A_low)
        a_high_gated = gates.unsqueeze(-1) * a_high

        return a_high_gated, gates, alpha, mu, spread

    def get_active_actions(
        self,
        a_high_gated: torch.Tensor,
        gates: torch.Tensor,
        mu: torch.Tensor,
        eps: float = None,
    ) -> List[torch.Tensor]:
        """Return per-batch active high-level actions sorted by temporal center."""
        eps = self.eps if eps is None else eps

        if a_high_gated.ndim != 3 or gates.ndim != 2 or mu.ndim != 2:
            raise ValueError("Expected a_high_gated=(B,H,d), gates=(B,H), and mu=(B,H)")

        active_actions = []
        for actions_b, gates_b, mu_b in zip(a_high_gated, gates, mu):
            active_idx = torch.nonzero(gates_b > eps, as_tuple=False).flatten()
            if active_idx.numel() == 0:
                active_actions.append(actions_b.new_empty((0, actions_b.shape[-1])))
                continue

            order = torch.argsort(mu_b[active_idx])
            active_actions.append(actions_b[active_idx[order]])

        return active_actions
