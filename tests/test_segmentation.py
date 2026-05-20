import torch

from pldm.models.segmentation import SoftSegmentation


def test_segmentation_shapes_and_ranges():
    batch_size, num_queries, horizon, latent_dim = 2, 3, 5, 7
    module = SoftSegmentation(tau=1.0, eps=0.3)

    q = torch.randn(batch_size, num_queries, latent_dim)
    a_low = torch.randn(batch_size, horizon, latent_dim)

    a_high, gates, alpha, mu, spread = module(q, a_low)

    assert a_high.shape == (batch_size, num_queries, latent_dim)
    assert gates.shape == (batch_size, num_queries)
    assert alpha.shape == (batch_size, num_queries, horizon)
    assert mu.shape == (batch_size, num_queries)
    assert spread.shape == (batch_size, num_queries)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(batch_size, num_queries))
    assert torch.all(gates > 0)
    assert torch.all(gates <= 1)


def test_active_actions_preserve_temporal_order():
    module = SoftSegmentation(eps=0.3)
    a_high = torch.tensor([[[10.0], [20.0], [30.0]]])
    gates = torch.tensor([[0.8, 0.9, 0.1]])
    mu = torch.tensor([[2.0, 0.0, 1.0]])

    active = module.get_active_actions(a_high, gates, mu)

    assert len(active) == 1
    assert torch.equal(active[0], torch.tensor([[20.0], [10.0]]))
