import torch

from pldm.models.query_generator import QueryGenerator


def test_query_generator_output_shape():
    batch_size, latent_dim, num_queries = 3, 8, 4
    model = QueryGenerator(
        latent_dim=latent_dim,
        num_queries=num_queries,
        hidden_dim=16,
    )

    z_t = torch.randn(batch_size, latent_dim)
    z_next = torch.randn(batch_size, latent_dim)

    out = model(z_t, z_next)

    assert out.shape == (batch_size, num_queries, latent_dim)


def test_query_generator_pools_patch_inputs():
    batch_size, patches, latent_dim, num_queries = 3, 5, 8, 4
    model = QueryGenerator(
        latent_dim=latent_dim,
        num_queries=num_queries,
        hidden_dim=16,
    )

    z_t = torch.randn(batch_size, patches, latent_dim)
    z_next = torch.randn(batch_size, patches, latent_dim)

    out = model(z_t, z_next)

    assert out.shape == (batch_size, num_queries, latent_dim)
