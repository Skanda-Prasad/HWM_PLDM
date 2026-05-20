import torch

from pldm.losses.consistency import consistency_loss


class AdditiveLowLevelModel(torch.nn.Module):
    def forward(self, z_current, action):
        return z_current + action


def test_consistency_loss_zero_when_prediction_matches_unroll():
    z_t = torch.zeros(2, 3)
    a_low = torch.tensor(
        [
            [[1.0, 0.0, 0.5], [0.0, 2.0, 0.5]],
            [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]],
        ]
    )
    z_pred_high = z_t + a_low.sum(dim=1)

    loss = consistency_loss(z_pred_high, z_t, a_low, AdditiveLowLevelModel())

    assert loss.item() == 0.0
