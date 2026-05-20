import torch

from pldm.losses.contiguity import contiguity_loss


def test_contiguity_loss_lower_for_concentrated_spread():
    concentrated = torch.tensor([[0.1, 0.2, 0.1]])
    scattered = torch.tensor([[2.0, 3.0, 4.0]])

    assert contiguity_loss(concentrated) < contiguity_loss(scattered)
