"""Gaussian mutation with boundary protection.

Mutation refines an inherited trait but cannot invent a new one: the total change since a
gene left its source universe is capped at ``max_drift``. That keeps the "source universe"
of every characteristic meaningful. Values never leave 0..100.
"""

from __future__ import annotations

import numpy as np

from earth import GENE_MAX, GENE_MIN, Earth


def gaussian_mutation(
    earth: Earth,
    rng: np.random.Generator,
    rate: float,
    sigma: float,
    max_drift: float = 10.0,
) -> Earth:
    """Each gene mutates with probability ``rate`` by N(0, sigma)."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    if max_drift < 0:
        raise ValueError("max_drift must not be negative")
    mask = rng.random(earth.genes.shape) < rate
    if not mask.any():
        return earth
    inherited = earth.genes - earth.mutation_delta  # value in the source universe
    noise = rng.normal(0.0, sigma, earth.genes.shape) * mask
    delta = np.clip(earth.mutation_delta + noise, -max_drift, max_drift)
    new_genes = np.clip(inherited + delta, GENE_MIN, GENE_MAX)
    return Earth(earth.earth_id, new_genes, earth.origins.copy(), new_genes - inherited, earth.generation)
