import torch
from torch.nn import functional as F


def _step_low_level_world_model(low_level_world_model, z_current, a_low):
    """Run one low-level latent action through a callable or JEPA-like model."""
    if hasattr(low_level_world_model, "predictor"):
        pred_output = low_level_world_model.predictor.forward_multiple(
            z_current.unsqueeze(0),
            a_low.unsqueeze(0),
            T=1,
        )
        return pred_output.predictions[-1]

    return low_level_world_model(z_current, a_low)


def consistency_loss(
    z_pred_high: torch.Tensor,
    z_t: torch.Tensor,
    a_low_sequence: torch.Tensor,
    low_level_world_model,
) -> torch.Tensor:
    z_current = z_t
    K = a_low_sequence.shape[1]
    for k in range(K):
        z_current = _step_low_level_world_model(
            low_level_world_model,
            z_current,
            a_low_sequence[:, k, :],
        )
    z_unroll = z_current
    return F.l1_loss(z_pred_high, z_unroll.detach())
