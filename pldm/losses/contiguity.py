import torch


def contiguity_loss(spread: torch.Tensor) -> torch.Tensor:
    return spread.mean()
