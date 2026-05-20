import torch

from pldm.models.idm import InverseDynamicsModel


def test_idm_output_shape():
    batch_size, patches, latent_dim = 3, 5, 7
    model = InverseDynamicsModel(latent_dim=latent_dim, hidden_dim=16)

    z_t = torch.randn(batch_size, patches, latent_dim)
    z_next = torch.randn(batch_size, patches, latent_dim)

    out = model(z_t, z_next)

    assert out.shape == (batch_size, latent_dim)


def test_idm_gradients_flow():
    batch_size, patches, latent_dim = 2, 4, 6
    model = InverseDynamicsModel(latent_dim=latent_dim, hidden_dim=12)

    z_t = torch.randn(batch_size, patches, latent_dim, requires_grad=True)
    z_next = torch.randn(batch_size, patches, latent_dim, requires_grad=True)

    loss = model(z_t, z_next).pow(2).mean()
    loss.backward()

    assert z_t.grad is not None
    assert z_next.grad is not None
    assert any(param.grad is not None for param in model.parameters())
